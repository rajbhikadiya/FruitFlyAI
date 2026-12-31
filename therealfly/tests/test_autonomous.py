"""Tests for Autonomous Connectome RL (`ConnectomeBrainPolicy`), `ForagingEnv`, live bridge auto modes, and chatbot intents."""
from __future__ import annotations

import json
import socket
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from body.foraging_env import ForagingEnv
from chatbot import FruitFlyChatbot, parse_intent
from cord.connectome_rl import ConnectomeBrainPolicy, extract_or_load_subgraph
from live_bridge import LiveSimRunner
from train_autonomous import load_trained_policy, save_checkpoint


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestAutonomousConnectome(unittest.TestCase):
    def test_subgraph_topology_and_dales_law_invariance(self):
        sg = extract_or_load_subgraph()
        self.assertGreater(int(sg["n_nodes"]), 500)
        self.assertGreater(len(sg["dn_local"]), 0)
        self.assertGreater(len(sg["prop_local"]), 0)
        self.assertGreater(len(sg["inter_local"]), 0)
        self.assertGreater(len(sg["mn_local"]), 100)

        pol = ConnectomeBrainPolicy(obs_dim=20, act_dim=6, subgraph=sg, include_oscillator_bank=False)
        with torch.no_grad():
            pol.edge_theta.add_(torch.randn_like(pol.edge_theta) * 0.5)
        w = pol.effective_connectome_weight()
        off_mask = (pol.conn_mask == 0)
        self.assertEqual(float(w[off_mask].abs().max().item()), 0.0)
        pos_edges = (pol.conn_mask == 1) & (pol.conn_sign > 0)
        neg_edges = (pol.conn_mask == 1) & (pol.conn_sign < 0)
        self.assertTrue(bool((w[pos_edges] > 0).all().item()))
        self.assertTrue(bool((w[neg_edges] < 0).all().item()))

        st = pol.init_state(2)
        obs = torch.zeros((2, 20), dtype=torch.float32)
        act, logp, val, next_st, mn = pol.act(obs, st, deterministic=True)
        self.assertEqual(tuple(act.shape), (2, 6))
        self.assertEqual(tuple(next_st.shape), tuple(st.shape))
        self.assertEqual(tuple(logp.shape), (2,))
        self.assertEqual(tuple(val.shape), (2,))
        self.assertEqual(tuple(mn.shape), (2, len(sg["mn_local"])))
        telem = pol.brain_telemetry(next_st)
        for key in ("spikes_per_sec", "vnc_active_frac", "DNa01_hz", "DNa02_hz", "DNg100_hz"):
            self.assertIn(key, telem)
            self.assertTrue(np.isfinite(telem[key]))

    def test_foraging_env_walk_and_fly_zero_qfrc(self):
        for task in ("walk", "fly"):
            env = ForagingEnv(task=task, max_steps=10, seed=1)
            try:
                obs = env.reset()
                self.assertEqual(obs.shape, (env.obs_dim,))
                self.assertTrue(np.all(np.isfinite(obs)))
                act = np.zeros(env.act_dim, dtype=np.float32)
                obs2, rew, done, info = env.step(act)
                self.assertEqual(obs2.shape, (env.obs_dim,))
                self.assertTrue(np.isfinite(rew))
                self.assertIsInstance(done, bool)
                self.assertIn("flower_pos", info)
                self.assertIn("flowers_collected", info)
                # Strictly zero external MuJoCo cheating forces
                self.assertEqual(float(np.abs(env.body.data.qfrc_applied).max()), 0.0)

                # Verify flower foraging touch increments counter & respawns target
                thorax_pos = env.body.data.xpos[env.body._thorax].copy()
                old_flower = env.flower_pos.copy()
                env.flower_pos = thorax_pos.copy()
                env.prev_dist = 0.0
                _, rew_touch, _, info_touch = env.step(act)
                self.assertGreaterEqual(info_touch["flowers_collected"], 1)
                self.assertGreater(rew_touch, 15.0)
                self.assertFalse(np.allclose(env.flower_pos, thorax_pos))
                self.assertFalse(np.allclose(env.flower_pos, old_flower))
            finally:
                env.close()

    def test_checkpoint_sparse_save_and_load_roundtrip(self):
        sg = extract_or_load_subgraph()
        pol = ConnectomeBrainPolicy(obs_dim=33, act_dim=6, subgraph=sg, include_oscillator_bank=False)
        tmp_dir = Path(__file__).resolve().parent / "_tmp_rl_test"
        tmp_dir.mkdir(exist_ok=True)
        ckpt = tmp_dir / "roundtrip.pt"
        try:
            save_checkpoint(ckpt, "fly", pol, {"tag": "unit-test"})
            self.assertLess(ckpt.stat().st_size, 2 * 1024 * 1024)
            pol2, meta = load_trained_policy(ckpt, subgraph=sg)
            self.assertEqual(meta.get("tag"), "unit-test")
            obs = torch.randn((1, 33), dtype=torch.float32)
            st1 = pol.init_state(1)
            st2 = pol2.init_state(1)
            with torch.no_grad():
                a1, _, _, _, _ = pol.act(obs, st1, deterministic=True)
                a2, _, _, _, _ = pol2.act(obs, st2, deterministic=True)
            self.assertTrue(torch.allclose(a1, a2, atol=1e-6))
        finally:
            if ckpt.exists():
                ckpt.unlink()
            try:
                tmp_dir.rmdir()
            except OSError:
                pass

    def test_live_bridge_auto_walk_and_auto_fly_stream(self):
        port = _free_port()
        runner = LiveSimRunner(mode="auto_walk", host="127.0.0.1", port=port)
        th = threading.Thread(target=runner.run_forever, kwargs={"max_seconds": 12.0}, daemon=True)
        th.start()
        try:
            deadline = time.time() + 10.0
            sock = None
            while time.time() < deadline:
                try:
                    sock = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                    break
                except OSError:
                    time.sleep(0.1)
            self.assertIsNotNone(sock, "Auto bridge failed to open TCP port in time")
            assert sock is not None

            f = sock.makefile("rw", encoding="utf-8", newline="\n")
            init_msg = json.loads(f.readline())
            self.assertEqual(init_msg["kind"], "init")
            self.assertEqual(init_msg["nbody"], 68)

            walk_frame = json.loads(f.readline())
            self.assertEqual(walk_frame["kind"], "frame")
            self.assertEqual(walk_frame["mode"], "connectome_auto_walk")
            self.assertEqual(len(walk_frame["flower_cm"]), 3)
            self.assertIn("flowers_collected", walk_frame)
            self.assertEqual(len(walk_frame["bodies"]), 68)
            self.assertIn("spikes_per_sec", walk_frame["brain"])

            # Switch dynamically to auto_fly over TCP
            f.write(json.dumps({"cmd": "set_mode", "mode": "auto_fly"}) + "\n")
            f.flush()
            fly_frame = None
            switch_deadline = time.time() + 8.0
            while time.time() < switch_deadline:
                line = f.readline()
                if not line:
                    break
                msg = json.loads(line)
                if msg.get("mode") == "connectome_auto_fly":
                    fly_frame = msg
                    break
            self.assertIsNotNone(fly_frame, "Did not receive connectome_auto_fly frame after set_mode")
            assert fly_frame is not None
            self.assertEqual(len(fly_frame["flower_cm"]), 3)
            self.assertEqual(len(fly_frame["bodies"]), 68)
            sock.close()
        finally:
            runner.stop()
            th.join(timeout=5.0)

    def test_chatbot_autonomous_intents_and_explanations(self):
        p_walk = parse_intent("behave like a bee")
        self.assertEqual(p_walk["intent"], "start_bridge")
        self.assertEqual(p_walk["slots"].get("mode"), "auto_walk")

        p_fly = parse_intent("start autonomous flight")
        self.assertEqual(p_fly["intent"], "start_bridge")
        self.assertEqual(p_fly["slots"].get("mode"), "auto_fly")

        p_train = parse_intent("train brain walk 10240 steps")
        self.assertEqual(p_train["intent"], "train_autonomous")
        self.assertEqual(p_train["slots"].get("rl_task"), "walk")
        self.assertEqual(p_train["slots"].get("rl_steps"), 10240)

        p_res = parse_intent("show rl results")
        self.assertEqual(p_res["intent"], "results_summary")
        self.assertEqual(p_res["slots"].get("topic"), "rl")

        bot = FruitFlyChatbot()
        try:
            exp = bot.handle("explain autonomous bee foraging")
            self.assertTrue(exp["ok"])
            self.assertIn("ConnectomeBrainPolicy", exp["reply"])
        finally:
            bot.close()

    def test_chatbot_live_lr_status_and_state(self):
        p_lr = parse_intent("what is the live learning rate")
        self.assertEqual(p_lr["intent"], "rl_live_status")
        bot = FruitFlyChatbot()
        try:
            res = bot.handle("live lr")
            self.assertTrue(res["ok"])
            self.assertIn("rl_live", res["state"])
        finally:
            bot.close()


if __name__ == "__main__":
    unittest.main()
