"""Tests for live_bridge.py: MuJoCo scene manifest, Unity binary mesh export, and TCP streaming."""
import json
import socket
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

from body.mujoco_body import load_model
import live_bridge as lb


class TestLiveBridge(unittest.TestCase):
    def test_scene_manifest_and_unity_binary_export(self):
        m = load_model(with_floor=True)
        manifest = lb.build_scene_manifest(m)
        self.assertEqual(manifest["nbody"], 68)
        self.assertEqual(len(manifest["bodies"]), 68)
        self.assertGreater(len(manifest["geoms"]), 30)

        with tempfile.TemporaryDirectory(prefix="flyviz_export_") as tmp:
            jp, bp = lb.export_unity_assets(Path(tmp))
            self.assertTrue(jp.exists())
            self.assertTrue(bp.exists())
            with bp.open("rb") as f:
                magic, n_meshes = struct.unpack("<II", f.read(8))
            self.assertEqual(magic, 0x464C594D)
            self.assertGreater(n_meshes, 50)

    def test_broadcaster_init_frame_and_command_roundtrip(self):
        received_cmds = []
        srv = lb.TelemetryBroadcaster(host="127.0.0.1", port=0, on_command=received_cmds.append)
        srv.set_init({"nbody": 68, "bodies": []})
        srv.start()
        try:
            port = srv._srv.getsockname()[1]
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as cli:
                f = cli.makefile("r", encoding="utf-8")
                init_msg = json.loads(f.readline())
                self.assertEqual(init_msg["kind"], "init")
                self.assertEqual(init_msg["nbody"], 68)

                srv.broadcast({"t": 0.01, "height_cm": 0.132})
                frame_msg = json.loads(f.readline())
                self.assertEqual(frame_msg["kind"], "frame")
                self.assertAlmostEqual(frame_msg["height_cm"], 0.132)

                cli.sendall(b'{"cmd":"pause"}\n')
                deadline = time.time() + 2.0
                while not received_cmds and time.time() < deadline:
                    time.sleep(0.02)
                self.assertEqual(received_cmds, [{"cmd": "pause"}])
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
