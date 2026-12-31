"""Tests for chatbot.py and its integration with Dashboard v2 & Web HTTP UI."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request

import chatbot as cb
import live_bridge as lb


class TestChatbot(unittest.TestCase):
    def test_intent_parser_covers_bridge_jobs_results_anatomy(self):
        p1 = cb.parse_intent("start bridge in position mode with DNa01+DNa02")
        self.assertEqual(p1["intent"], "start_bridge")
        self.assertEqual(p1["slots"]["mode"], "position")
        self.assertEqual(p1["slots"]["driver"], "DNa01+DNa02")

        p2 = cb.parse_intent("switch to force mode and disable proprio and set k to 1.4")
        self.assertEqual(p2["intent"], "bridge_control")
        self.assertEqual(p2["slots"]["mode"], "force")
        self.assertEqual(p2["slots"]["proprio"], False)
        self.assertAlmostEqual(p2["slots"]["k_gain"], 1.4)

        p3 = cb.parse_intent("run openloop DNg100+DNb08 for 1.5s seeds 0 1")
        self.assertEqual(p3["intent"], "run_openloop")
        self.assertEqual(p3["slots"]["driver"], "DNg100+DNb08")
        self.assertAlmostEqual(p3["slots"]["seconds"], 1.5)
        self.assertEqual(p3["slots"]["seeds"], [0, 1])

        p4 = cb.parse_intent("check sign for femur_T1_left")
        self.assertEqual(p4["intent"], "inspect_anatomy")
        self.assertEqual(p4["slots"]["anatomy_term"], "femur_T1_left")

        p5 = cb.parse_intent("summarize cord v3")
        self.assertEqual(p5["intent"], "results_summary")
        self.assertEqual(p5["slots"]["topic"], "cord_v3")

        p6 = cb.parse_intent("export unity meshes")
        self.assertEqual(p6["intent"], "unity_action")
        self.assertEqual(p6["slots"]["unity_action"], "export")

        p7 = cb.parse_intent("start flying")
        self.assertEqual(p7["intent"], "start_bridge")
        self.assertEqual(p7["slots"]["mode"], "flight")

        p8 = cb.parse_intent("switch to flight mode")
        self.assertEqual(p8["intent"], "bridge_control")
        self.assertEqual(p8["slots"]["mode"], "flight")

        p9 = cb.parse_intent("land")
        self.assertEqual(p9["intent"], "bridge_control")
        self.assertEqual(p9["slots"]["mode"], "position")

    def test_results_and_anatomy_lookups_from_real_artifacts(self):
        bot = cb.FruitFlyChatbot()
        try:
            res_all = bot.handle("show results")
            self.assertTrue(res_all["ok"])
            self.assertEqual(res_all["intent"], "results_summary")
            self.assertIn("Anatomical Maps", res_all["reply"])
            self.assertIn("Motor map", res_all["reply"])

            res_sign = bot.handle("check sign for femur_T1_left")
            self.assertTrue(res_sign["ok"])
            self.assertIn("femur_T1_left", res_sign["reply"])
            self.assertIn("sign=-1", res_sign["reply"])

            res_exp = bot.handle("why does pure force fall?")
            self.assertTrue(res_exp["ok"])
            self.assertIn("openloop_v3", res_exp["reply"])

            res_dn = bot.handle("how many DNg100 neurons?")
            self.assertTrue(res_dn["ok"])
            self.assertIn("descending_neuron", res_dn["reply"])

            res_unity = bot.handle("unity status")
            self.assertTrue(res_unity["ok"])
            self.assertIn("unity_fly_viz", res_unity["reply"])
        finally:
            bot.close()

    def test_live_bridge_controller_tcp_roundtrip_and_commands(self):
        cmds = []
        srv = lb.TelemetryBroadcaster(host="127.0.0.1", port=0, on_command=cmds.append)
        srv.set_init({"nbody": 68, "floor_z": -0.132, "bodies": [], "geoms": []})
        srv.start()
        port = srv._srv.getsockname()[1]

        bot = cb.FruitFlyChatbot(bridge=cb.BridgeController(host="127.0.0.1", port=port))
        try:
            bot.bridge.ensure_listener()
            deadline = time.time() + 3.0
            while (not bot.bridge.snapshot()["connected"] or srv.n_clients < 1) and time.time() < deadline:
                time.sleep(0.02)
            self.assertTrue(bot.bridge.snapshot()["connected"])
            self.assertGreaterEqual(srv.n_clients, 1)

            srv.broadcast(
                {
                    "t": 0.42,
                    "mode": "connectome_force",
                    "driver": "DNg100",
                    "proprio": True,
                    "height_cm": 0.1234,
                    "pitch_rad": 0.01,
                    "roll_rad": -0.02,
                    "forward_cm_s": 0.5,
                    "contacts_dyn": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                    "tibia_rad": [0.1] * 6,
                    "brain": {
                        "spikes_per_sec": 30000.0,
                        "vnc_active_frac": 0.19,
                        "DNa01_hz": 0.0,
                        "DNa02_hz": 12.0,
                        "DNg100_hz": 150.0,
                        "DNb08_hz": 0.0,
                        "MDN_hz": 15.0,
                        "DNp09_hz": 0.0,
                    },
                }
            )
            deadline = time.time() + 3.0
            while bot.bridge.snapshot()["frame"] is None and time.time() < deadline:
                time.sleep(0.02)

            telem = bot.handle("telemetry status")
            self.assertTrue(telem["ok"])
            self.assertIn("0.1234 cm", telem["reply"])
            self.assertIn("19.0%", telem["reply"])

            c_res = bot.handle("switch bridge to position and drive DNa01+DNa02")
            self.assertTrue(c_res["ok"])
            p_res = bot.handle("pause")
            self.assertTrue(p_res["ok"])

            deadline = time.time() + 3.0
            while len(cmds) < 3 and time.time() < deadline:
                time.sleep(0.02)
            self.assertIn({"cmd": "set_mode", "mode": "position"}, cmds)
            self.assertIn({"cmd": "set_driver", "driver": "DNa01+DNa02"}, cmds)
            self.assertIn({"cmd": "pause"}, cmds)
        finally:
            bot.close()
            srv.close()

    def test_job_manager_and_chatbot_job_lifecycle(self):
        bot = cb.FruitFlyChatbot()
        try:
            start_res = bot.handle("run flybody check")
            self.assertTrue(start_res["ok"])
            self.assertEqual(start_res["intent"], "run_diagnostic")
            job_id = start_res["actions"][0]["job_id"]

            deadline = time.time() + 15.0
            while time.time() < deadline:
                j = bot.jobs.get_job(job_id)
                if j is not None and j.status != "running":
                    break
                time.sleep(0.05)

            st_res = bot.handle("job status")
            self.assertTrue(st_res["ok"])
            self.assertIn(f"#{job_id}", st_res["reply"])

            log_res = bot.handle(f"show job log #{job_id}")
            self.assertTrue(log_res["ok"])
            self.assertIn("FlyBody loaded successfully!", log_res["reply"])
        finally:
            bot.close()

    def test_web_server_health_state_and_chat_roundtrip(self):
        bot = cb.FruitFlyChatbot()
        srv = cb.create_web_server(bot, host="127.0.0.1", port=0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{srv.server_port}"
        try:
            with urllib.request.urlopen(f"{base}/", timeout=3.0) as r:
                html = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                self.assertIn("FRUITFLYAI", html)

            with urllib.request.urlopen(f"{base}/api/health", timeout=3.0) as r:
                self.assertEqual(json.loads(r.read().decode("utf-8")), {"ok": True, "offline": True})

            with urllib.request.urlopen(f"{base}/api/state", timeout=3.0) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertIn("bridge", st)
                self.assertIn("jobs", st)

            req = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps({"message": "show results"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as r:
                body = json.loads(r.read().decode("utf-8"))
                self.assertTrue(body["ok"])
                self.assertEqual(body["intent"], "results_summary")
                self.assertIn("Anatomical Maps", body["reply"])

            bad = urllib.request.Request(
                f"{base}/api/chat",
                data=b'{"message": ""}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad, timeout=3.0)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.shutdown()
            srv.server_close()
            bot.close()

    def test_dashboard_instantiates_milestones_and_chatbot_cleanly(self):
        import tkinter as tk
        import fruitflyai_dashboard_v2 as dash

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display unavailable: {exc}")
        root.withdraw()
        app = dash.Dashboard(root)
        try:
            rows = app._milestone_rows()
            self.assertGreaterEqual(len(rows), 6)
            res = app.chatbot.handle("help")
            self.assertTrue(res["ok"])
            self.assertIn("Offline Task Chatbot", res["reply"])
        finally:
            app._on_close()


if __name__ == "__main__":
    unittest.main()
