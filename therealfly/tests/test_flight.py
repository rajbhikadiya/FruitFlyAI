"""Tests for body/flight.py aerodynamic lift, hover stability, and live_bridge flight mode."""
import json
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

import mujoco

from body.flight import FlightController, load_flight_model
from body.mujoco_body import MujocoBody


class TestFlight(unittest.TestCase):
    def test_flight_model_preserves_68_bodies_and_ellipsoid_fluid(self):
        m = load_flight_model(with_floor=True)
        self.assertEqual(m.nbody, 68)
        fluid_geoms = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in range(m.ngeom)
            if "fluid" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
            and m.geom_fluid[g, 0] > 0.0
        ]
        self.assertEqual(sorted(fluid_geoms), ["wing_left_fluid", "wing_right_fluid"])

    def test_aerodynamic_takeoff_versus_zero_wing_power(self):
        m = load_flight_model(with_floor=True)
        body = MujocoBody(mode="position", timestep_s=0.0001, strict=False, model=m)
        ctrl = FlightController(body.model, body.data)
        try:
            # 1) With wing power=1.0, aerodynamic wingbeat lift elevates thorax off floor cleanly
            for _ in range(30):  # 0.30 s
                freq = ctrl.step(duration_s=0.010, target_height_cm=0.90, power=1.0)
            st_air = body.state()
            self.assertGreater(freq, 200.0)
            self.assertEqual(st_air["warnings"], 0)
            self.assertGreater(st_air["body_height"], 0.40)
            self.assertLess(abs(st_air["body_roll"]), 0.25)

            # 2) Reset with power=0.0: zero fake linear lift -> remains near floor under gravity
            ctrl.reset()
            for _ in range(20):  # 0.20 s
                freq_off = ctrl.step(duration_s=0.010, target_height_cm=0.90, power=0.0)
            st_off = body.state()
            self.assertEqual(freq_off, 0.0)
            self.assertLess(st_off["body_height"], 0.16)
        finally:
            body.close()

    def test_live_bridge_streams_connectome_flight_frames(self):
        py = sys.executable
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.Popen(
            [
                py,
                str(root / "live_bridge.py"),
                "--host",
                "127.0.0.1",
                "--port",
                "8769",
                "--mode",
                "flight",
                "--max-seconds",
                "12.0",
            ],
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            sock = None
            for _ in range(80):
                try:
                    sock = socket.create_connection(("127.0.0.1", 8769), timeout=2.0)
                    break
                except OSError:
                    time.sleep(0.15)
            self.assertIsNotNone(sock, "live_bridge --mode flight did not accept TCP connections")
            with sock:
                sock.settimeout(10.0)
                f = sock.makefile("r", encoding="utf-8")
                init_msg = json.loads(f.readline())
                self.assertEqual(init_msg["kind"], "init")
                self.assertEqual(len(init_msg["bodies"]), 68)

                frames = [json.loads(f.readline()) for _ in range(6)]
                self.assertEqual(frames[0]["mode"], "connectome_flight")
                self.assertGreater(frames[0]["brain"]["wing_freq_hz"], 150.0)
                self.assertGreater(frames[-1]["height_cm"], frames[0]["height_cm"])
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
