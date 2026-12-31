"""
Live Connectome + MuJoCo Simulation Streamer & Unity 3D Bridge.

Streams real-time 68-body kinematics (`xpos`, `xquat`), claw touch forces,
leg tibia joint angles, and connectome neural telemetry (DNa01, DNa02, DNg100,
MDN, DNp09, VNC active fraction, motor-pool rates) over a localhost TCP
JSON-Lines socket (`127.0.0.1:8766`) for the Unity 3D visualizer and dashboard.

Also exports the compiled MuJoCo visual meshes + hierarchy into a compact
binary bundle (`fly_meshes.bin` + `fly_scene.json`) so Unity renders the exact
Drosophila anatomical geometry (red compound eyes, translucent wings, segmented
abdomen, and 6 articulated multi-segment legs) in 1:1 registration with MuJoCo.

Usage:
    python live_bridge.py                         # live FlyBrainBio + MujocoBody
    python live_bridge.py --mode position         # connectome rates modulating position servos
    python live_bridge.py --replay build/openloop_DRIVE+PROPRIO_0.npz
    python live_bridge.py --export-unity ../unity_fly_viz/Assets/StreamingAssets
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import mujoco
import numpy as np

from therealfly.data import FLYBRAIN_ROOT

if str(FLYBRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(FLYBRAIN_ROOT))

from body.coupling import Coupling, MotorMap  # noqa: E402
from body.flight import FlightController, load_flight_model  # noqa: E402
from body.mujoco_body import MujocoBody, load_model  # noqa: E402
from body.proprioception import Proprioception, load_groups, measured_ranges  # noqa: E402
from body.signs import load_signs  # noqa: E402
from cord.fast_brain import FlyBrainBio  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766
CONTROL_DT_S = 0.010
LIF_STEPS_PER_STEP = 50
SCALE_RAD_POSITION = 0.35  # rad modulation around standing pose in position-assist mode

VALID_MODES = ("force", "position", "flight", "auto_walk", "auto_fly")

LEG_TIBIA_NAMES = (
    "tibia_T1_left",
    "tibia_T1_right",
    "tibia_T2_left",
    "tibia_T2_right",
    "tibia_T3_left",
    "tibia_T3_right",
)

DRIVERS = {
    "DNg100": ("DNg100",),
    "DNa01+DNa02": ("DNa01", "DNa02"),
    "DNg100+DNb08": ("DNg100", "DNb08"),
    "NODRIVE": (),
}


def build_scene_manifest(model: mujoco.MjModel) -> dict:
    """Extract the 68 bodies, visual geoms, and material colors from compiled MuJoCo model."""
    bodies = []
    for b in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
        bodies.append({"id": int(b), "name": name})

    geoms = []
    for g in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
        body_id = int(model.geom_bodyid[g])
        gtype = int(model.geom_type[g])
        group = int(model.geom_group[g])
        mat_id = int(model.geom_matid[g])
        rgba = (
            [float(x) for x in model.mat_rgba[mat_id]]
            if mat_id >= 0
            else [float(x) for x in model.geom_rgba[g]]
        )
        # Skip collision-only capsules/ellipsoids (group 3/4/5) and wing fluid/inertial boxes
        is_floor = gname == "floor"
        if not is_floor and group not in (0, 1, 2):
            continue
        if rgba[3] <= 0.0:
            continue

        mesh_id = int(model.geom_dataid[g]) if gtype == int(mujoco.mjtGeom.mjGEOM_MESH) else -1
        mesh_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
            if mesh_id >= 0
            else None
        )
        geoms.append({
            "id": int(g),
            "name": gname,
            "body_id": body_id,
            "type": gtype,
            "pos": [float(x) for x in model.geom_pos[g]],
            "quat": [float(x) for x in model.geom_quat[g]],
            "size": [float(x) for x in model.geom_size[g]],
            "rgba": rgba,
            "mesh_id": mesh_id,
            "mesh_name": mesh_name,
        })

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    floor_z = float(model.geom_pos[floor_id][2]) if floor_id >= 0 else -0.132

    return {
        "nbody": int(model.nbody),
        "floor_z": floor_z,
        "bodies": bodies,
        "geoms": geoms,
    }


def export_unity_assets(out_dir: Path, with_floor: bool = True) -> tuple[Path, Path]:
    """
    Export compiled MuJoCo fly meshes (`fly_meshes.bin`) and scene manifest
    (`fly_scene.json`) into `out_dir` (e.g. Unity `Assets/StreamingAssets`).

    Binary format (little-endian):
      uint32 magic (0x464C594D = 'FLYM')
      uint32 n_meshes
      For each mesh:
        int32 mesh_id
        uint32 n_verts
        uint32 n_faces
        float32[n_verts * 3] positions (MuJoCo coordinates: cm, right-handed Z-up)
        float32[n_verts * 3] normals
        int32[n_faces * 3] triangle indices
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = load_model(with_floor=with_floor)
    manifest = build_scene_manifest(m)

    used_mesh_ids = sorted({g["mesh_id"] for g in manifest["geoms"] if g["mesh_id"] >= 0})
    bin_path = out_dir / "fly_meshes.bin"
    json_path = out_dir / "fly_scene.json"

    with bin_path.open("wb") as f:
        f.write(struct.pack("<II", 0x464C594D, len(used_mesh_ids)))
        for mid in used_mesh_ids:
            vadr = int(m.mesh_vertadr[mid])
            vnum = int(m.mesh_vertnum[mid])
            fadr = int(m.mesh_faceadr[mid])
            fnum = int(m.mesh_facenum[mid])
            verts = np.asarray(m.mesh_vert[vadr : vadr + vnum], dtype=np.float32)
            # MuJoCo stores per-vertex normals in mesh_normal indexed by mesh_normaladr
            nadr = int(m.mesh_normaladr[mid])
            nnum = int(m.mesh_normalnum[mid])
            if nnum == vnum:
                norms = np.asarray(m.mesh_normal[nadr : nadr + nnum], dtype=np.float32)
            else:
                norms = np.zeros_like(verts, dtype=np.float32)
            faces = np.asarray(m.mesh_face[fadr : fadr + fnum], dtype=np.int32)
            f.write(struct.pack("<iII", int(mid), int(vnum), int(fnum)))
            f.write(verts.tobytes())
            f.write(norms.tobytes())
            f.write(faces.tobytes())

    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return json_path, bin_path


class TelemetryBroadcaster:
    """Thread-safe localhost TCP JSON-Lines server pushing frames to connected clients."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, on_command=None):
        self.host = host
        self.port = int(port)
        self.on_command = on_command
        self._lock = threading.Lock()
        self._clients: list[socket.socket] = []
        self._running = False
        self._srv: socket.socket | None = None
        self._init_line: bytes | None = None

    def set_init(self, payload: dict) -> None:
        self._init_line = (json.dumps({"kind": "init", **payload}) + "\n").encode("utf-8")

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.host, self.port))
        self._srv.listen(8)
        self._srv.settimeout(0.25)
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self) -> None:
        while self._running and self._srv is not None:
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._clients.append(conn)
                init_line = self._init_line
            if init_line is not None:
                try:
                    conn.sendall(init_line)
                except OSError:
                    pass
            threading.Thread(target=self._read_loop, args=(conn,), daemon=True).start()

    def _read_loop(self, conn: socket.socket) -> None:
        buf = b""
        while self._running:
            try:
                chunk = conn.recv(4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    cmd = json.loads(line.decode("utf-8"))
                    if self.on_command is not None:
                        self.on_command(cmd)
                except Exception:
                    pass
        with self._lock:
            if conn in self._clients:
                self._clients.remove(conn)
        try:
            conn.close()
        except OSError:
            pass

    def broadcast(self, frame: dict) -> None:
        data = (json.dumps({"kind": "frame", **frame}) + "\n").encode("utf-8")
        with self._lock:
            clients = list(self._clients)
        dead = []
        for c in clients:
            try:
                c.sendall(data)
            except OSError:
                dead.append(c)
        if dead:
            with self._lock:
                for c in dead:
                    if c in self._clients:
                        self._clients.remove(c)

    @property
    def n_clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def close(self) -> None:
        self._running = False
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass
            self._srv = None
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()


class LiveSimRunner:
    """Runs live Connectome + MuJoCo (or .npz replay) and broadcasts frames."""

    def __init__(
        self,
        mode: str = "force",
        driver: str = "DNg100",
        use_proprio: bool = True,
        delay_ms: float = 1.8,
        syn_tau_ms: float = 5.0,
        replay_path: Path | None = None,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        on_frame=None,
    ):
        self.mode = mode
        self.driver = driver
        self.use_proprio = bool(use_proprio)
        self.delay_ms = float(delay_ms)
        self.syn_tau_ms = float(syn_tau_ms)
        self.replay_path = Path(replay_path) if replay_path else None
        self.on_frame = on_frame

        self.paused = False
        self.reset_requested = False
        self.speed = 1.0
        self.k_gain = 1.0
        self._stop = False
        self._lock = threading.Lock()

        self.broadcaster = TelemetryBroadcaster(host, port, on_command=self._handle_command)

    def _handle_command(self, cmd: dict) -> None:
        action = str(cmd.get("cmd", "")).lower()
        with self._lock:
            if action == "pause":
                self.paused = True
            elif action == "resume":
                self.paused = False
            elif action == "reset":
                self.reset_requested = True
            elif action == "set_mode" and cmd.get("mode") in VALID_MODES:
                self.mode = cmd["mode"]
                self.reset_requested = True
            elif action == "set_driver" and cmd.get("driver") in DRIVERS:
                self.driver = cmd["driver"]
            elif action == "set_proprio":
                self.use_proprio = bool(cmd.get("enabled", True))
            elif action == "set_k":
                self.k_gain = float(np.clip(float(cmd.get("k", 1.0)), 0.0, 3.0))
            elif action == "set_speed":
                self.speed = float(np.clip(float(cmd.get("speed", 1.0)), 0.1, 4.0))

    def _pose_payload(self, model: mujoco.MjModel, data: mujoco.MjData) -> list[list[float]]:
        pos = np.asarray(data.xpos, dtype=np.float64)
        quat = np.asarray(data.xquat, dtype=np.float64)
        out = []
        for b in range(model.nbody):
            out.append([
                round(float(pos[b, 0]), 5),
                round(float(pos[b, 1]), 5),
                round(float(pos[b, 2]), 5),
                round(float(quat[b, 0]), 5),
                round(float(quat[b, 1]), 5),
                round(float(quat[b, 2]), 5),
                round(float(quat[b, 3]), 5),
            ])
        return out

    @staticmethod
    def _make_sim(mode: str, k_gain: float, mm: MotorMap, signs: dict):
        if mode == "flight":
            fmodel = load_flight_model(with_floor=True)
            body = MujocoBody(mode="position", timestep_s=0.0001, strict=False, model=fmodel)
            flight = FlightController(body.model, body.data)
            coupling = Coupling(mm, body.joints(), K=k_gain, signs=signs)
            return body, coupling, flight
        body = MujocoBody(mode=mode, timestep_s=0.0001, strict=False)
        coupling = Coupling(mm, body.joints(), K=k_gain, signs=signs)
        return body, coupling, None

    @staticmethod
    def _load_auto_session(mode: str):
        import torch
        from body.foraging_env import ForagingEnv
        from cord.connectome_rl import ConnectomeBrainPolicy, extract_or_load_subgraph
        from train_autonomous import RL_DIR, load_trained_policy

        task = "fly" if mode == "auto_fly" else "walk"
        env = ForagingEnv(task=task, max_steps=5000 if task == "fly" else 2500, seed=7)
        ckpt = RL_DIR / f"{task}_connectome_ppo.pt"
        if ckpt.exists():
            policy, meta = load_trained_policy(ckpt)
            trained = True
        else:
            sg = extract_or_load_subgraph()
            policy = ConnectomeBrainPolicy(obs_dim=env.obs_dim, act_dim=env.act_dim, subgraph=sg)
            policy.eval()
            meta = {}
            trained = False
        obs = env.reset()
        state = policy.init_state(1)
        return env, policy, obs, state, trained, meta, torch

    def run_forever(self, max_seconds: float | None = None) -> None:
        if self.replay_path is not None:
            self._run_replay(max_seconds=max_seconds)
            return

        current_mode = self.mode
        mm = MotorMap.load()
        signs = load_signs()

        # Lazy state containers for both classic bio-connectome & trained autonomous RL connectome
        body = None
        coupling = None
        flight = None
        brain = None
        vnc = None
        proprio = None
        dn_rec = None
        record = None
        brain_state = None

        auto_env = None
        auto_policy = None
        auto_obs = None
        auto_state = None
        auto_trained = False
        auto_torch = None
        auto_session_flowers = 0

        def _enter_mode(mode_name: str):
            nonlocal body, coupling, flight, brain, vnc, proprio, dn_rec, record, brain_state
            nonlocal auto_env, auto_policy, auto_obs, auto_state, auto_trained, auto_torch
            if auto_env is not None:
                auto_env.close()
                auto_env = None
            if body is not None:
                body.close()
                body = None

            if mode_name in ("auto_walk", "auto_fly"):
                auto_env, auto_policy, auto_obs, auto_state, auto_trained, _meta, auto_torch = self._load_auto_session(mode_name)
                return auto_env.body.model
            body, coupling, flight = self._make_sim(mode_name, self.k_gain, mm, signs)
            if brain is None:
                brain = FlyBrainBio(delay_ms=self.delay_ms, syn_tau_ms=self.syn_tau_ms)
                vnc = np.array([s.startswith("vnc_") or ("ascending" in s) for s in brain.superclass], dtype=bool)
                dn_rec = OrderedDict()
                for t in ("DNa01", "DNa02", "DNg100", "DNb08", "MDN", "DNp09"):
                    dn_rec[t] = np.flatnonzero(brain.types == t).astype(np.int64)
            proprio = Proprioception(load_groups(), body.joints(), measured_ranges())
            wing_mn_idx = np.array(
                sorted({int(m["index"]) for m in mm.neurons if m.get("class") == "wing"}),
                dtype=np.int64,
            )
            record = dict(coupling.record())
            record.update({f"__dn_{k}": v for k, v in dn_rec.items()})
            if len(wing_mn_idx):
                record["__wing_mns"] = wing_mn_idx
            brain_state = None
            return body.model

        init_model = _enter_mode(current_mode)
        manifest = build_scene_manifest(init_model)
        self.broadcaster.set_init(manifest)
        self.broadcaster.start()
        start_wall = time.perf_counter()

        try:
            while not self._stop:
                with self._lock:
                    paused = self.paused
                    do_reset = self.reset_requested
                    req_mode = self.mode
                    req_driver = self.driver
                    use_prop = self.use_proprio
                    k_gain = self.k_gain
                    speed = self.speed
                    self.reset_requested = False

                if do_reset or req_mode != current_mode:
                    current_mode = req_mode
                    _enter_mode(current_mode)

                if paused:
                    time.sleep(0.05)
                    continue

                t_step0 = time.perf_counter()
                if current_mode in ("auto_walk", "auto_fly"):
                    sub_steps = 4 if current_mode == "auto_fly" else 1
                    last_info = {}
                    frame_dt = sub_steps * auto_env.dt_ctrl
                    for _ in range(sub_steps):
                        prev_fl = int(auto_env.flowers_collected)
                        with auto_torch.no_grad():
                            act, _, _, auto_state, _ = auto_policy.act(
                                auto_torch.from_numpy(auto_obs).unsqueeze(0),
                                auto_state,
                                deterministic=True,
                            )
                        auto_obs, _rew, done, last_info = auto_env.step(act[0].cpu().numpy())
                        delta_fl = int(auto_env.flowers_collected) - prev_fl
                        if delta_fl > 0:
                            auto_session_flowers += delta_fl
                        if done:
                            auto_obs = auto_env.reset()
                            auto_state = auto_policy.init_state(1)

                    b_cur = auto_env.body
                    st_new = b_cur.state()
                    tibia = [round(float(st_new["joint_angles"].get(j, 0.0)), 4) for j in LEG_TIBIA_NAMES]
                    telem = auto_policy.brain_telemetry(auto_state)
                    wfreq = float(last_info.get("beat_freq_hz", 218.0 if current_mode == "auto_fly" else 0.0))
                    ckpt_tag = "Trained RL Connectome" if auto_trained else "Untrained Connectome (run train_autonomous.py)"
                    if current_mode == "auto_fly":
                        mode_name = "connectome_auto_fly"
                        mode_label = f"Autonomous Bee-Fly ({ckpt_tag}, flowers={auto_session_flowers})"
                    else:
                        mode_name = "connectome_auto_walk"
                        mode_label = f"Autonomous Bee-Walk ({ckpt_tag}, flowers={auto_session_flowers})"

                    frame = {
                        "t": round(float(st_new["time_s"]), 4),
                        "mode": mode_name,
                        "label": mode_label,
                        "driver": "RL-Connectome" if auto_trained else "RL-Untrained",
                        "proprio": True,
                        "height_cm": round(float(st_new["body_height"]), 5),
                        "pitch_rad": round(float(st_new["body_pitch"]), 4),
                        "roll_rad": round(float(st_new["body_roll"]), 4),
                        "forward_cm_s": round(float(st_new["forward_velocity"]), 4),
                        "xy_cm": [round(float(st_new["xy_position"][0]), 4), round(float(st_new["xy_position"][1]), 4)],
                        "flower_cm": [round(float(x), 4) for x in auto_env.flower_pos],
                        "flowers_collected": int(auto_session_flowers),
                        "contacts_dyn": [round(float(st_new["contacts"][k]), 4) for k in ("T1L", "T1R", "T2L", "T2R", "T3L", "T3R")],
                        "tibia_rad": tibia,
                        "bodies": self._pose_payload(b_cur.model, b_cur.data),
                        "brain": {
                            **telem,
                            "wing_freq_hz": round(wfreq, 1),
                            "knee_pools_hz": {},
                        },
                    }
                    self.broadcaster.broadcast(frame)
                    if self.on_frame is not None:
                        self.on_frame(frame)
                    if max_seconds is not None and (time.perf_counter() - start_wall) >= max_seconds:
                        break
                    elapsed = time.perf_counter() - t_step0
                    target_dt = frame_dt / speed
                    if elapsed < target_dt:
                        time.sleep(target_dt - elapsed)
                    continue

                coupling.K = k_gain
                st = body.state()

                drive = {}
                dtypes = DRIVERS.get(req_driver, ("DNg100",))
                if dtypes:
                    idx = np.concatenate([dn_rec[t] for t in dtypes if t in dn_rec and len(dn_rec[t])])
                    if len(idx):
                        drive[tuple(int(i) for i in idx)] = 150.0
                if use_prop:
                    drive.update(proprio.drive(st))

                out = brain.run(drive, LIF_STEPS_PER_STEP, record=record, seed=0, state=brain_state)
                brain_state = out["_state"]

                pool_hz = coupling.pool_rates(out)
                wingbeat_hz = 0.0
                if flight is not None:
                    dng_hz = float(np.mean(out["__dn_DNg100"]))
                    dna1_hz = float(np.mean(out["__dn_DNa01"]))
                    dna2_hz = float(np.mean(out["__dn_DNa02"]))
                    dnp_hz = float(np.mean(out["__dn_DNp09"]))
                    wing_hz = float(np.mean(out["__wing_mns"])) if "__wing_mns" in out else 0.0
                    is_idle = req_driver == "NODRIVE" or dnp_hz > 40.0
                    target_h = 0.25 if is_idle else (0.95 + min(0.55, (dng_hz + wing_hz) / 360.0))
                    pitch_target = 0.68 if is_idle else 0.45
                    yaw_turn = float(np.clip((dna1_hz - dna2_hz) / 80.0, -1.0, 1.0))
                    power = 0.0 if (req_driver == "NODRIVE" and k_gain < 0.05) else (0.85 if is_idle else max(0.75, k_gain))
                    wingbeat_hz = flight.step(
                        duration_s=CONTROL_DT_S,
                        target_height_cm=target_h,
                        target_pitch_rad=pitch_target,
                        yaw_turn_cmd=yaw_turn,
                        power=power,
                    )
                else:
                    if current_mode == "position":
                        # Modulate around standing pose qpos0 while keeping position servos active
                        raw_ctrl = coupling.step(pool_hz, CONTROL_DT_S)
                        ctrl = {}
                        for name, val in raw_ctrl.items():
                            pol = coupling.policies[name]
                            if pol.dof == "adhesion":
                                ctrl[name] = val
                            else:
                                # val in [lo, hi]; offset gently around rest (0.0)
                                ctrl[name] = float(np.clip(pol.rest + val * SCALE_RAD_POSITION, pol.ctrl_range[0], pol.ctrl_range[1]))
                    else:
                        ctrl = coupling.step(pool_hz, CONTROL_DT_S)

                    body.set_ctrl(ctrl)
                    body.step(CONTROL_DT_S)
                st_new = body.state()

                fired = out["_fired"]
                vnc_frac = float(vnc[fired].mean()) if len(vnc) else 0.0
                tibia = [round(float(st_new["joint_angles"].get(j, 0.0)), 4) for j in LEG_TIBIA_NAMES]

                leg_rates = OrderedDict()
                for leg in ("T1", "T2", "T3"):
                    for side in ("L", "R"):
                        fl = pool_hz.get(f"{leg}{side}:femur-tibia:flexor", 0.0)
                        ex = pool_hz.get(f"{leg}{side}:femur-tibia:extensor", 0.0)
                        leg_rates[f"{leg}{side}"] = [round(float(fl), 1), round(float(ex), 1)]

                if current_mode == "flight":
                    mode_name = "connectome_flight"
                    mode_label = f"Connectome Wing-Drive + WBPG Flight Assist ({wingbeat_hz:.0f} Hz Aerodynamics)"
                elif current_mode == "force":
                    mode_name = "connectome_force"
                    mode_label = "Connectome Pure (Force Mode, Zero Hand-Tuned Controller)"
                else:
                    mode_name = "connectome_position"
                    mode_label = "Connectome + Standing Position Servo (Visualization Assist)"

                frame = {
                    "t": round(float(st_new["time_s"]), 4),
                    "mode": mode_name,
                    "label": mode_label,
                    "driver": req_driver,
                    "proprio": use_prop,
                    "height_cm": round(float(st_new["body_height"]), 5),
                    "pitch_rad": round(float(st_new["body_pitch"]), 4),
                    "roll_rad": round(float(st_new["body_roll"]), 4),
                    "forward_cm_s": round(float(st_new["forward_velocity"]), 4),
                    "xy_cm": [round(float(st_new["xy_position"][0]), 4), round(float(st_new["xy_position"][1]), 4)],
                    "contacts_dyn": [round(float(st_new["contacts"][k]), 4) for k in ("T1L", "T1R", "T2L", "T2R", "T3L", "T3R")],
                    "tibia_rad": tibia,
                    "bodies": self._pose_payload(body.model, body.data),
                    "brain": {
                        "spikes_per_sec": round(float(out["_spikes_per_sec"]), 1),
                        "vnc_active_frac": round(vnc_frac, 4),
                        "DNa01_hz": round(float(np.mean(out["__dn_DNa01"])), 1),
                        "DNa02_hz": round(float(np.mean(out["__dn_DNa02"])), 1),
                        "DNg100_hz": round(float(np.mean(out["__dn_DNg100"])), 1),
                        "DNb08_hz": round(float(np.mean(out["__dn_DNb08"])), 1),
                        "MDN_hz": round(float(np.mean(out["__dn_MDN"])), 1),
                        "DNp09_hz": round(float(np.mean(out["__dn_DNp09"])), 1),
                        "wing_freq_hz": round(float(wingbeat_hz), 1),
                        "knee_pools_hz": leg_rates,
                    },
                }
                self.broadcaster.broadcast(frame)
                if self.on_frame is not None:
                    self.on_frame(frame)

                if max_seconds is not None and (time.perf_counter() - start_wall) >= max_seconds:
                    break
                elapsed = time.perf_counter() - t_step0
                target_dt = CONTROL_DT_S / speed
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
        finally:
            if auto_env is not None:
                auto_env.close()
            if body is not None:
                body.close()
            self.broadcaster.close()

    def _run_replay(self, max_seconds: float | None = None) -> None:
        z = np.load(self.replay_path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        body = MujocoBody(mode="force", timestep_s=0.0001, strict=False)
        self.broadcaster.set_init(build_scene_manifest(body.model))
        self.broadcaster.start()

        joint_names = [str(x) for x in z["joint_names"]]
        qpos_map = []
        for idx_col, jn in enumerate(joint_names):
            jid = mujoco.mj_name2id(body.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid >= 0:
                qpos_map.append((idx_col, int(body.model.jnt_qposadr[jid])))

        n_steps = len(z["time"])
        start_wall = time.perf_counter()
        k = 0
        try:
            while not self._stop:
                with self._lock:
                    paused = self.paused
                    do_reset = self.reset_requested
                    speed = self.speed
                    self.reset_requested = False
                if do_reset:
                    k = 0
                if paused:
                    time.sleep(0.05)
                    continue

                body.reset()
                angles = z["joint_angles"][k]
                for col_i, qadr in qpos_map:
                    body.data.qpos[qadr] = float(angles[col_i])
                body.data.qpos[0] = float(z["xy_position"][k, 0])
                body.data.qpos[1] = float(z["xy_position"][k, 1])
                body.data.qpos[2] = float(z["body_height"][k] + body.floor_z)
                mujoco.mj_kinematics(body.model, body.data)

                tibia_idx = [joint_names.index(j) if j in joint_names else -1 for j in LEG_TIBIA_NAMES]
                tibia = [round(float(angles[i]), 4) if i >= 0 else 0.0 for i in tibia_idx]

                frame = {
                    "t": round(float(z["time"][k]), 4),
                    "mode": "replay",
                    "label": f"Replay: {meta.get('condition', 'trial')} seed {meta.get('seed', 0)}",
                    "driver": ",".join(meta.get("drive", {}).get("types", [])),
                    "proprio": bool(meta.get("proprio", False)),
                    "height_cm": round(float(z["body_height"][k]), 5),
                    "pitch_rad": round(float(z["body_pitch"][k]), 4),
                    "roll_rad": round(float(z["body_roll"][k]), 4),
                    "forward_cm_s": round(float(z["forward_velocity"][k]), 4),
                    "xy_cm": [round(float(z["xy_position"][k, 0]), 4), round(float(z["xy_position"][k, 1]), 4)],
                    "contacts_dyn": [round(float(x), 4) for x in z["contacts"][k]],
                    "tibia_rad": tibia,
                    "bodies": self._pose_payload(body.model, body.data),
                    "brain": {
                        "spikes_per_sec": round(float(z["brain_spikes_per_sec"][k]), 1),
                        "vnc_active_frac": 0.0,
                        "DNa01_hz": 0.0,
                        "DNa02_hz": 0.0,
                        "DNg100_hz": 0.0,
                        "DNb08_hz": 0.0,
                        "MDN_hz": 0.0,
                        "DNp09_hz": 0.0,
                        "knee_pools_hz": {},
                    },
                }
                self.broadcaster.broadcast(frame)
                if self.on_frame is not None:
                    self.on_frame(frame)

                k = (k + 1) % n_steps
                if max_seconds is not None and (time.perf_counter() - start_wall) >= max_seconds:
                    break
                time.sleep(CONTROL_DT_S / speed)
        finally:
            if auto_env is not None:
                auto_env.close()
            if body is not None:
                body.close()
            self.broadcaster.close()

    def stop(self) -> None:
        self._stop = True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Live FlyBrainBio + MuJoCo Unity telemetry bridge")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--mode", choices=VALID_MODES, default="force")
    ap.add_argument("--driver", choices=tuple(DRIVERS), default="DNg100")
    ap.add_argument("--no-proprio", action="store_true")
    ap.add_argument("--replay", type=Path, default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--export-unity", type=Path, default=None, help="Export fly_scene.json + fly_meshes.bin and exit")
    args = ap.parse_args(argv)

    if args.export_unity is not None:
        jp, bp = export_unity_assets(args.export_unity)
        print(f"Exported Unity assets:\n  {jp}\n  {bp}")
        return 0

    runner = LiveSimRunner(
        mode=args.mode,
        driver=args.driver,
        use_proprio=not args.no_proprio,
        replay_path=args.replay,
        host=args.host,
        port=args.port,
    )
    print(f"Streaming FlyBrain + MuJoCo telemetry on tcp://{args.host}:{args.port} (mode={args.mode}, driver={args.driver})", flush=True)
    runner.run_forever(max_seconds=args.max_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
