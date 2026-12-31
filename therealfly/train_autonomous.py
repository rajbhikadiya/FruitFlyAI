"""
Autonomous Connectome RL Trainer (Sparse FlyEM Subgraph Neural Brain).

Trains the FlyEM connectome-constrained neural network (`ConnectomeBrainPolicy`)
in parallel `MuJoCo` environments (`ForagingEnv`) on:
  - `walk`: Pure force-actuated standing, walking & bee-like flower foraging (`biasprm = 0`)
  - `fly`: Pure aerodynamic neural wing flight & flower foraging (zero `qfrc_applied`
           external lift/attitude cheats)

Uses parallel two-timescale Parameter-Space Augmented Random Search (ARS V2-t / ES)
directly on the 13,816 active Dale's-law FlyEM connectome synapses, sensory projections,
biological leak/biases, optional spinal/VNC E-I CPG oscillators (`walk`), and neuromotor
readout/reflex weights — eliminating 500 Hz white-noise shaking instability during learning.

Saves compact sparse-connectome checkpoints under `build/rl/<task>_connectome_ppo.pt`
and honest benchmark stats under `build/rl/autonomous_training_summary.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
torch.set_num_threads(1)

from body.flight import load_flight_model
from body.foraging_env import ForagingEnv
from body.mujoco_body import load_model
from cord.connectome_rl import ConnectomeBrainPolicy, extract_or_load_subgraph

PROJECT_DIR = Path(__file__).resolve().parent
RL_DIR = PROJECT_DIR / "build" / "rl"


def evaluate_policy(
    task: str,
    policy: ConnectomeBrainPolicy,
    n_episodes: int = 4,
    max_steps: int | None = None,
    seed: int = 100,
) -> dict:
    """Evaluate a deterministic ConnectomeBrainPolicy cleanly in single-env MuJoCo."""
    env = ForagingEnv(task=task, max_steps=max_steps, seed=seed)
    policy.eval()
    rets, lens, flowers, heights, stayed = [], [], [], [], []
    try:
        for _ in range(n_episodes):
            obs = env.reset()
            state = policy.init_state(1)
            ep_ret = 0.0
            ep_h = []
            done = False
            last_info = {}
            while not done:
                with torch.no_grad():
                    act, _, _, state, _ = policy.act(torch.from_numpy(obs).unsqueeze(0), state, deterministic=True)
                obs, rew, done, last_info = env.step(act[0].cpu().numpy())
                ep_ret += rew
                ep_h.append(last_info["height_cm"])
            rets.append(ep_ret)
            lens.append(env.step_count * env.dt_ctrl)
            flowers.append(last_info.get("flowers_collected", 0))
            heights.append(float(np.mean(ep_h)))
            stayed.append(not last_info.get("fell", True))
    finally:
        env.close()
    return {
        "episodes": n_episodes,
        "mean_return": round(float(np.mean(rets)), 3),
        "mean_duration_s": round(float(np.mean(lens)), 3),
        "mean_height_cm": round(float(np.mean(heights)), 4),
        "mean_flowers": round(float(np.mean(flowers)), 3),
        "survived_full_count": int(sum(stayed)),
    }


def save_checkpoint(path: Path, task: str, policy: ConnectomeBrainPolicy, meta: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save state_dict keeping sparse edge_theta minimal (< 1 MB)
    sd = {}
    for k, v in policy.state_dict().items():
        if k in ("conn_mask", "conn_sign"):
            continue
        if k == "edge_theta":
            rows, cols = torch.nonzero(policy.conn_mask, as_tuple=True)
            sd["sparse_edge_theta"] = v[rows, cols].detach().cpu()
        else:
            sd[k] = v.detach().cpu()
    torch.save(
        {
            "task": task,
            "obs_dim": policy.obs_dim,
            "act_dim": policy.act_dim,
            "neural_substeps": policy.neural_substeps,
            "include_oscillator_bank": policy.include_oscillator_bank,
            "state": sd,
            "meta": meta,
        },
        path,
    )
    return path


def load_trained_policy(path: Path, subgraph: dict | None = None) -> tuple[ConnectomeBrainPolicy, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy = ConnectomeBrainPolicy(
        obs_dim=int(ckpt["obs_dim"]),
        act_dim=int(ckpt["act_dim"]),
        subgraph=subgraph,
        neural_substeps=int(ckpt.get("neural_substeps", 3)),
        include_oscillator_bank=bool(ckpt.get("include_oscillator_bank", False)),
    )
    sd = dict(ckpt["state"])
    if "sparse_edge_theta" in sd:
        theta = torch.zeros_like(policy.edge_theta)
        rows, cols = torch.nonzero(policy.conn_mask, as_tuple=True)
        theta[rows, cols] = sd.pop("sparse_edge_theta")
        sd["edge_theta"] = theta
    policy.load_state_dict(sd, strict=False)
    policy.eval()
    return policy, ckpt.get("meta", {})


def _pack_actor(pol: ConnectomeBrainPolicy, rows: torch.Tensor, cols: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    parts, sigs = [], []
    e_vec = pol.edge_theta.detach()[rows, cols].numpy().ravel()
    parts.append(e_vec)
    sigs.append(np.full(len(e_vec), 0.03, dtype=np.float32))
    for name in ("leak_logit", "bio_bias"):
        v = getattr(pol, name).detach().numpy().ravel()
        parts.append(v)
        sigs.append(np.full(len(v), 0.04, dtype=np.float32))
    for p in (pol.sensory_proj.weight, pol.sensory_proj.bias):
        v = p.detach().numpy().ravel()
        parts.append(v)
        sigs.append(np.full(len(v), 0.05, dtype=np.float32))
    if pol.n_osc > 0:
        for p in (pol.osc_w, pol.osc_leak, pol.osc_drive.weight, pol.osc_drive.bias):
            v = p.detach().numpy().ravel()
            parts.append(v)
            sigs.append(np.full(len(v), 0.08, dtype=np.float32))
    for mod, s in ((pol.motor_head, 0.14), (pol.reflex_head, 0.18)):
        for p in (mod.weight, mod.bias):
            v = p.detach().numpy().ravel()
            parts.append(v)
            sigs.append(np.full(len(v), s, dtype=np.float32))
    return np.concatenate(parts).astype(np.float32), np.concatenate(sigs).astype(np.float32)


def _unpack_actor(
    vec: np.ndarray,
    pol: ConnectomeBrainPolicy,
    rows: torch.Tensor,
    cols: torch.Tensor,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
) -> None:
    off = 0
    n_e = int(rows.numel())
    with torch.no_grad():
        pol.edge_theta.zero_()
        pol.edge_theta[rows, cols] = torch.from_numpy(vec[off : off + n_e])
        off += n_e
        for name in ("leak_logit", "bio_bias"):
            p = getattr(pol, name)
            n = p.numel()
            p.copy_(torch.from_numpy(vec[off : off + n].reshape(p.shape)))
            off += n
        for p in (pol.sensory_proj.weight, pol.sensory_proj.bias):
            n = p.numel()
            p.copy_(torch.from_numpy(vec[off : off + n].reshape(p.shape)))
            off += n
        if pol.n_osc > 0:
            for p in (pol.osc_w, pol.osc_leak, pol.osc_drive.weight, pol.osc_drive.bias):
                n = p.numel()
                p.copy_(torch.from_numpy(vec[off : off + n].reshape(p.shape)))
                off += n
        for mod in (pol.motor_head, pol.reflex_head):
            for p in (mod.weight, mod.bias):
                n = p.numel()
                p.copy_(torch.from_numpy(vec[off : off + n].reshape(p.shape)))
                off += n
        pol.obs_mean.copy_(torch.from_numpy(obs_mean))
        pol.obs_std.copy_(torch.from_numpy(obs_std))


def _centered_ranks(x: np.ndarray) -> np.ndarray:
    """Rank-transform rewards symmetrically into [-0.5, 0.5] (Salimans et al. 2017 ES)."""
    ranks = np.empty(len(x), dtype=np.float32)
    ranks[np.argsort(x)] = np.arange(len(x), dtype=np.float32)
    return ranks / max(1, len(x) - 1) - 0.5


def train_task(
    task: str,
    total_steps: int = 45,
    n_workers: int = 8,
    n_dirs: int = 20,
    top_b: int = 12,
    lr: float = 0.032,
    seed: int = 0,
    resume: bool = False,
) -> dict:
    """
    Train `ConnectomeBrainPolicy` autonomously on `task` ('walk' or 'fly').
    Uses Antithetic Rank-Transformed Evolution Strategies + Adam directly on active
    FlyEM connectome synapses, sensory/oscillator circuits, and motor/reflex heads.
    """
    n_iters = int(total_steps) if total_steps <= 400 else max(30, min(100, total_steps // 1000))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 17)

    sg = extract_or_load_subgraph()
    shared_model = load_flight_model(with_floor=True) if task == "fly" else load_model(with_floor=True)
    envs = [ForagingEnv(task=task, seed=seed * 100 + i, shared_model=shared_model) for i in range(n_workers)]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)

    include_osc = (task == "walk")
    base_pol = ConnectomeBrainPolicy(
        obs_dim=envs[0].obs_dim,
        act_dim=envs[0].act_dim,
        subgraph=sg,
        neural_substeps=3,
        include_oscillator_bank=include_osc,
    )
    ckpt_path = RL_DIR / f"{task}_connectome_ppo.pt"
    prior_before = None
    if resume and ckpt_path.exists():
        loaded_pol, prev_meta = load_trained_policy(ckpt_path, subgraph=sg)
        if loaded_pol.obs_dim == envs[0].obs_dim and loaded_pol.act_dim == envs[0].act_dim:
            base_pol.load_state_dict(loaded_pol.state_dict())
            prior_before = prev_meta.get("before")
            print(f"[{task}] Resuming warm from {ckpt_path.name} (prev after={prev_meta.get('after')})", flush=True)

    rows, cols = torch.nonzero(base_pol.conn_mask, as_tuple=True)
    worker_pols = [
        ConnectomeBrainPolicy(
            obs_dim=envs[0].obs_dim,
            act_dim=envs[0].act_dim,
            subgraph=sg,
            neural_substeps=3,
            include_oscillator_bank=include_osc,
        )
        for _ in range(n_workers)
    ]

    before = evaluate_policy(task, base_pol, n_episodes=4, seed=seed + 500)
    print(f"[{task}] Baseline before run: {before}", flush=True)

    theta, sigma_base = _pack_actor(base_pol, rows, cols)
    if task == "walk":
        # Gentle exploration in force mode preserves 1.5s standing stability while stepping legs
        sigma_base = sigma_base * 0.40
    if resume and prior_before is not None:
        sigma_base = sigma_base * 0.45
    tot_d = len(theta)
    adam_m = np.zeros_like(theta)
    adam_v = np.zeros_like(theta)
    obs_mean = base_pol.obs_mean.detach().numpy().copy()
    obs_std = base_pol.obs_std.detach().numpy().copy()
    obs_m2 = (obs_std ** 2).astype(np.float32) * 1000.0
    obs_count = 1000.0 if (resume and prior_before is not None) else 1.0

    def _run_episode(args):
        wid, w_vec, ep_seed, o_m, o_s = args
        wp = worker_pols[wid]
        _unpack_actor(w_vec, wp, rows, cols, o_m, o_s)
        wp.eval()
        env = envs[wid]
        env.rng = np.random.default_rng(ep_seed)
        obs = env.reset()
        st = wp.init_state(1)
        ep_ret = 0.0
        obs_hist = []
        with torch.no_grad():
            for _ in range(env.max_steps):
                obs_hist.append(obs)
                act, _, _, st, _ = wp.act(torch.from_numpy(obs).unsqueeze(0), st, deterministic=True)
                obs, rew, done, inf = env.step(act[0].numpy())
                ep_ret += rew
                if done:
                    break
        return (
            float(ep_ret),
            float(env.step_count * env.dt_ctrl),
            int(inf.get("flowers_collected", 0)),
            np.asarray(obs_hist, dtype=np.float32),
        )

    best_ret = -1e9
    best_theta = theta.copy()
    best_om, best_os = obs_mean.copy(), obs_std.copy()
    total_sim_steps = 0
    t0 = time.perf_counter()
    warmup_iters = 0 if (resume and prior_before is not None) else max(4, n_iters // 6)
    history: list[dict] = []

    live_path = RL_DIR / "live_training_status.json"
    RL_DIR.mkdir(parents=True, exist_ok=True)

    def _write_live_status(running: bool, payload: dict) -> None:
        tmp = RL_DIR / "live_training_status.json.tmp"
        data = {
            "running": bool(running),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            **payload,
        }
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, live_path)
        except Exception:
            pass

    _write_live_status(
        True,
        {
            "task": task,
            "iter": 0,
            "total_iters": int(n_iters),
            "steps": 0,
            "lr": round(float(lr), 6),
            "sigma_scale": 1.0,
            "eval_ret": float(before["mean_return"]),
            "best_ret": float(before["mean_return"]),
            "eval_s": float(before["mean_duration_s"]),
            "flowers": float(before["mean_flowers"]),
            "elapsed_s": 0.0,
            "history": [],
        },
    )

    try:
        for it in range(1, n_iters + 1):
            anneal = 0.35 + 0.65 * (0.5 * (1.0 + np.cos(np.pi * (it - 1) / max(1, n_iters - 1))))
            sigma_cur = sigma_base * float(anneal)
            lr_cur = lr * (0.4 + 0.6 * float(anneal))

            u = rng.standard_normal((n_dirs, tot_d)).astype(np.float32)
            deltas = u * sigma_cur[None, :]
            ep_seeds = rng.integers(0, 100000, size=n_dirs)
            jobs = []
            for k in range(n_dirs):
                jobs.append((theta + deltas[k], int(ep_seeds[k]), obs_mean, obs_std))
                jobs.append((theta - deltas[k], int(ep_seeds[k]), obs_mean, obs_std))

            res = []
            for b0 in range(0, len(jobs), n_workers):
                batch = [(i, *jobs[b0 + i]) for i in range(min(n_workers, len(jobs) - b0))]
                res.extend(list(pool.map(_run_episode, batch)))

            r_pos = np.array([res[2 * k][0] for k in range(n_dirs)], dtype=np.float64)
            r_neg = np.array([res[2 * k + 1][0] for k in range(n_dirs)], dtype=np.float64)
            dur_all = [x[1] for x in res]
            total_sim_steps += sum(int(round(d / envs[0].dt_ctrl)) for d in dur_all)

            if it <= warmup_iters:
                all_o = np.concatenate([x[3] for x in res], axis=0)
                if len(all_o) > 1:
                    bm = all_o.mean(axis=0)
                    bv = all_o.var(axis=0)
                    bn = float(len(all_o))
                    tot_n = obs_count + bn
                    dm = bm - obs_mean
                    obs_mean = (obs_mean + dm * (bn / tot_n)).astype(np.float32)
                    obs_m2 = obs_m2 + bv * bn + (dm ** 2) * (obs_count * bn / tot_n)
                    obs_count = tot_n
                    obs_std = np.maximum(np.sqrt(obs_m2 / obs_count), 0.15).astype(np.float32)

            # Rank-transformed antithetic ES gradient + Adam momentum
            ranks = _centered_ranks(np.concatenate([r_pos, r_neg]))
            rk_p, rk_n = ranks[:n_dirs], ranks[n_dirs:]
            max_rk = np.maximum(rk_p, rk_n)
            order = np.argsort(max_rk)[::-1][:top_b]
            grad_u = np.zeros_like(theta)
            for k in order:
                grad_u += float(rk_p[k] - rk_n[k]) * u[k]
            grad_u /= float(top_b)
            grad_scaled = (grad_u * (sigma_cur / np.maximum(sigma_base, 1e-6))) - 0.002 * theta

            adam_m = 0.85 * adam_m + 0.15 * grad_scaled
            adam_v = 0.99 * adam_v + 0.01 * (grad_scaled ** 2)
            m_hat = adam_m / (1.0 - 0.85 ** it)
            v_hat = adam_v / (1.0 - 0.99 ** it)
            step_scale = lr_cur * (sigma_base / 0.15)
            theta = theta + step_scale * (m_hat / (np.sqrt(v_hat) + 1e-5))

            eval_jobs = [(i, theta, 500 + i, obs_mean, obs_std) for i in range(n_workers)]
            ev_res = list(pool.map(_run_episode, eval_jobs))
            ev_ret = float(np.mean([x[0] for x in ev_res]))
            ev_s = float(np.mean([x[1] for x in ev_res]))
            ev_fl = float(np.mean([x[2] for x in ev_res]))

            if it >= warmup_iters and ev_ret > best_ret:
                best_ret = ev_ret
                best_theta = theta.copy()
                best_om, best_os = obs_mean.copy(), obs_std.copy()
            elif best_ret == -1e9:
                best_theta = theta.copy()
                best_om, best_os = obs_mean.copy(), obs_std.copy()

            entry = {
                "iter": int(it),
                "steps": int(total_sim_steps),
                "lr": round(float(lr_cur), 6),
                "sigma_scale": round(float(anneal), 4),
                "eval_ret": round(ev_ret, 3),
                "best_ret": round(float(best_ret), 3),
                "eval_s": round(ev_s, 4),
                "flowers": round(ev_fl, 3),
            }
            history.append(entry)
            _write_live_status(
                True,
                {
                    "task": task,
                    "total_iters": int(n_iters),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    **entry,
                    "history": history[-60:],
                },
            )
            print(
                f"[{task}] iter {it:3d}/{n_iters} steps={total_sim_steps:6d} lr={lr_cur:.5f} "
                f"eval_ret={ev_ret:+7.2f} eval_s={ev_s:.3f}s flowers={ev_fl:.2f} "
                f"(best={best_ret:+7.2f}, {time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
    finally:
        pool.shutdown(wait=True)
        for e in envs:
            e.close()
        last_pt = history[-1] if history else {"iter": 0, "steps": 0, "lr": round(float(lr), 6), "sigma_scale": 0.0, "eval_ret": 0.0, "best_ret": float(best_ret), "eval_s": 0.0, "flowers": 0.0}
        _write_live_status(
            False,
            {
                "task": task,
                "total_iters": int(n_iters),
                "elapsed_s": round(time.perf_counter() - t0, 1),
                **last_pt,
                "history": history[-60:],
            },
        )

    _unpack_actor(best_theta, base_pol, rows, cols, best_om, best_os)
    after = evaluate_policy(task, base_pol, n_episodes=4, seed=seed + 900)
    print(f"[{task}] Evaluation AFTER RL: {after}", flush=True)

    meta = {
        "task": task,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "algorithm": "Rank-Transformed Sparse Connectome ES+Adam",
        "iterations": int(n_iters),
        "total_sim_steps": int(total_sim_steps),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "n_bio_neurons": base_pol.n_bio,
        "n_bio_synapses": int(base_pol.conn_mask.sum().item()),
        "before": prior_before if prior_before is not None else before,
        "after": after,
        "history": history,
    }
    ckpt_path = RL_DIR / f"{task}_connectome_ppo.pt"
    save_checkpoint(ckpt_path, task, base_pol, meta)
    print(f"[{task}] Saved checkpoint -> {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB)", flush=True)
    return meta


def plot_training_curves(summary: dict, out_path: Path = RL_DIR / "training_curves.png") -> Path | None:
    """Save PNG chart of learning progress, LR schedule, and before/after RL gains."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    tasks = [t for t in ("walk", "fly") if isinstance(summary.get(t), dict)]
    if not tasks:
        return None

    fig, axes = plt.subplots(len(tasks), 2, figsize=(11, 4.0 * len(tasks)), squeeze=False)
    for row_i, tname in enumerate(tasks):
        info = summary[tname]
        hist = info.get("history") or []
        ax_ret, ax_dur = axes[row_i, 0], axes[row_i, 1]
        if hist:
            xs = [h["iter"] for h in hist]
            rets = [h["eval_ret"] for h in hist]
            bests = [h["best_ret"] for h in hist]
            lrs = [h["lr"] for h in hist]
            durs = [h["eval_s"] for h in hist]
            ax_ret.plot(xs, rets, label="Eval Return", color="#38bdf8", linewidth=1.6)
            ax_ret.plot(xs, bests, label="Best Return", color="#34d399", linewidth=2.0)
            ax_lr = ax_ret.twinx()
            ax_lr.plot(xs, lrs, "--", label="LR", color="#f59e0b", linewidth=1.4)
            ax_lr.set_ylabel("Learning Rate", color="#f59e0b")
            ax_ret.set_title(f"{tname.upper()} — Learning Curve & LR Schedule")
            ax_ret.set_xlabel("Iteration")
            ax_ret.set_ylabel("Return")
            ax_ret.legend(loc="upper left", fontsize=8)
            ax_dur.plot(xs, durs, label="Duration (s)", color="#a78bfa", linewidth=1.8)
            ax_dur.set_title(f"{tname.upper()} — Survival / Flight Duration (s)")
            ax_dur.set_xlabel("Iteration")
            ax_dur.set_ylabel("Seconds")
        else:
            bef = info.get("before", {})
            aft = info.get("after", {})
            labels = ["Return", "Duration x100", "Height x10", "Flowers x20"]
            v_b = [bef.get("mean_return", 0), bef.get("mean_duration_s", 0) * 100, bef.get("mean_height_cm", 0) * 10, bef.get("mean_flowers", 0) * 20]
            v_a = [aft.get("mean_return", 0), aft.get("mean_duration_s", 0) * 100, aft.get("mean_height_cm", 0) * 10, aft.get("mean_flowers", 0) * 20]
            x = np.arange(len(labels))
            ax_ret.bar(x - 0.18, v_b, width=0.35, label="Before RL", color="#64748b")
            ax_ret.bar(x + 0.18, v_a, width=0.35, label="After RL", color="#34d399")
            ax_ret.set_xticks(x, labels)
            ax_ret.set_title(f"{tname.upper()} — Before vs After RL (Final Eval)")
            ax_ret.legend(fontsize=8)
            ax_dur.bar(["Before", "After"], [bef.get("mean_duration_s", 0), aft.get("mean_duration_s", 0)], color=["#64748b", "#38bdf8"])
            ax_dur.set_title(f"{tname.upper()} — Mean Episode Duration (s)")
            ax_dur.set_ylabel("Seconds")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train FlyEM Connectome Neural Brain via Autonomous RL in MuJoCo")
    ap.add_argument("--task", choices=("walk", "fly", "both"), default="both")
    ap.add_argument("--steps", type=int, default=45, help="Number of ES+Adam iterations (e.g. 45)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.028)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="Render build/rl/training_curves.png from existing summary JSON")
    args = ap.parse_args(argv)

    tasks = ("walk", "fly") if args.task == "both" else (args.task,)
    summary = {}
    summary_path = RL_DIR / "autonomous_training_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    if args.plot_only:
        chart = plot_training_curves(summary)
        print(f"Wrote training chart -> {chart}" if chart else "No training summary found to plot.")
        return 0

    for t in tasks:
        summary[t] = train_task(
            task=t,
            total_steps=args.steps,
            n_workers=args.workers,
            lr=args.lr,
            seed=args.seed,
            resume=args.resume,
        )

    RL_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote training summary -> {summary_path}")
    chart = plot_training_curves(summary)
    if chart:
        print(f"Wrote training chart -> {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
