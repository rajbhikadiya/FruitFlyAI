"""
FruitFlyAI Offline Task Chatbot (CLI + Local Web UI + Embeddable Agent Core)

100% offline deterministic NLP parser, connectome/MuJoCo telemetry controller,
async scientific job runner, and factual knowledge responder with zero external
APIs.

Capabilities:
  - Control live_bridge.py (start/stop force, position, or .npz replay modes;
    pause, resume, reset; switch descending neuron drivers, proprioception, K
    gain, and speed multiplier; inspect real-time 68-body + brain telemetry).
  - Run & monitor background tasks (diagnose_*.py, verify_coupling_signs.py,
    compare_stability.py, test_timing_matched.py, cord.rhythm_v3, body.openloop,
    pytest suites, Unity mesh export) with live logs and cancellation.
  - Answer questions directly from disk artifacts (cord_v3_rhythm.json,
    openloop_v3_summary.json, cord_rhythm.json, motor_map.json, sign_map.json,
    proprio_map.json, body/actuators.json, and graph.npz cell types).

Usage:
    python chatbot.py                       # interactive terminal chatbot
    python chatbot.py --web                 # local Web Chat UI on http://127.0.0.1:8768
    python chatbot.py --ask "show results"  # single-turn CLI query
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser

import numpy as np

from therealfly.data import FLYBRAIN_ROOT, GRAPH

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
BUILD_DIR = PROJECT_DIR / "build"
UNITY_DIR = ROOT_DIR / "unity_fly_viz"
UNITY_EXE = UNITY_DIR / "Build" / "FruitFlyAI_3D.exe"
UNITY_EDITOR = Path(r"C:\Program Files\Unity\Hub\Editor\6000.4.10f1\Editor\Unity.exe")

DIAGNOSTIC_SCRIPTS = {
    "coupling": ("Coupling sign verification", "verify_coupling_signs.py"),
    "signs": ("Coupling sign verification", "verify_coupling_signs.py"),
    "rate_windows": ("Neural rate windows", "diagnose_rate_windows.py"),
    "neural_commands": ("Neural commands", "diagnose_neural_commands.py"),
    "stability": ("Stability comparison", "compare_stability.py"),
    "timing_matched": ("Timing-matched closed-loop test", "test_timing_matched.py"),
    "long_closed_loop": ("Long closed-loop test", "long_closed_loop_test.py"),
    "flybody": ("FlyBody smoke check", "../test_flybody.py"),
    "inspect": ("Artifact inspector", "../inspect_results.py"),
}

VALID_DRIVERS = ("DNg100", "DNa01+DNa02", "DNg100+DNb08", "NODRIVE")
VALID_OPENLOOP_CONDITIONS = ("DRIVE", "DRIVE+PROPRIO", "SCRAMBLED", "NODRIVE")


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _base_env() -> dict[str, str]:
    env = os.environ.copy()
    if FLYBRAIN_ROOT.exists():
        cur = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{FLYBRAIN_ROOT}{os.pathsep}{cur}" if cur else str(FLYBRAIN_ROOT)
    return env


@dataclass
class JobRecord:
    job_id: int
    label: str
    command: list[str]
    cwd: Path
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    returncode: int | None = None
    status: str = "running"
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=500))
    proc: subprocess.Popen | None = field(default=None, repr=False)

    def to_dict(self, tail: int = 20) -> dict:
        now = self.finished_at or time.time()
        return {
            "job_id": self.job_id,
            "label": self.label,
            "command": self.command,
            "status": self.status,
            "returncode": self.returncode,
            "elapsed_s": round(max(0.0, now - self.started_at), 2),
            "tail": list(self.lines)[-tail:],
            "started_str": datetime.fromtimestamp(self.started_at).strftime("%H:%M:%S"),
        }


class JobManager:
    """Thread-safe manager for allowlisted background Python/simulator tasks."""

    def __init__(self, python_exe: str | None = None, on_event=None):
        self.python_exe = python_exe or sys.executable
        self.on_event = on_event
        self._lock = threading.Lock()
        self._next_id = 1
        self._jobs: list[JobRecord] = []

    def start(self, label: str, args: list[str], cwd: Path = PROJECT_DIR) -> JobRecord:
        cmd = [self.python_exe, *args]
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=_base_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with self._lock:
            job = JobRecord(job_id=self._next_id, label=label, command=cmd, cwd=cwd, proc=proc)
            self._next_id += 1
            self._jobs.append(job)
        threading.Thread(target=self._pump, args=(job,), daemon=True).start()
        return job

    def _pump(self, job: JobRecord) -> None:
        assert job.proc is not None and job.proc.stdout is not None
        try:
            for line in job.proc.stdout:
                clean = line.rstrip("\r\n")
                with self._lock:
                    job.lines.append(clean)
                if self.on_event is not None:
                    self.on_event("job_log", {"job_id": job.job_id, "line": clean})
            rc = job.proc.wait()
            with self._lock:
                job.returncode = rc
                job.finished_at = time.time()
                if job.status != "stopped":
                    job.status = "done" if rc == 0 else "failed"
        except Exception as exc:
            with self._lock:
                job.lines.append(f"[job error] {exc}")
                job.finished_at = time.time()
                if job.status != "stopped":
                    job.status = "failed"
        if self.on_event is not None:
            self.on_event("job_done", job.to_dict(tail=25))

    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [j.to_dict(tail=10) for j in self._jobs]

    def get_job(self, ref: int | str | None = None) -> JobRecord | None:
        with self._lock:
            if not self._jobs:
                return None
            if ref is None:
                return self._jobs[-1]
            if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
                jid = int(ref)
                for j in self._jobs:
                    if j.job_id == jid:
                        return j
            ref_low = str(ref).lower()
            for j in reversed(self._jobs):
                if ref_low in j.label.lower():
                    return j
            return None

    def active_jobs(self) -> list[JobRecord]:
        with self._lock:
            return [j for j in self._jobs if j.status == "running"]

    def stop_job(self, ref: int | str | None = None) -> JobRecord | None:
        with self._lock:
            target = None
            if ref is not None and (isinstance(ref, int) or str(ref).isdigit()):
                jid = int(ref)
                for j in self._jobs:
                    if j.job_id == jid:
                        target = j
                        break
            else:
                for j in reversed(self._jobs):
                    if j.status == "running":
                        if ref is None or str(ref).lower() in j.label.lower():
                            target = j
                            break
            if target is None or target.proc is None or target.status != "running":
                return None
            target.status = "stopped"
            try:
                target.proc.terminate()
            except Exception:
                pass
            return target

    def stop_all(self) -> None:
        with self._lock:
            running = [j for j in self._jobs if j.status == "running" and j.proc is not None]
        for j in running:
            self.stop_job(j.job_id)


class BridgeController:
    """Manages live_bridge.py lifecycle and TCP JSON-Lines telemetry/commands."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8766,
        python_exe: str | None = None,
        on_telemetry=None,
        on_log=None,
    ):
        self.host = host
        self.port = int(port)
        self.python_exe = python_exe or sys.executable
        self.on_telemetry = on_telemetry
        self.on_log = on_log

        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._listener_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._connected = False
        self._latest_init: dict | None = None
        self._latest_frame: dict | None = None
        self._logs: deque[str] = deque(maxlen=150)

        self.mode: str = "force"
        self.driver: str = "DNg100"
        self.proprio: bool = True
        self.paused: bool = False
        self.k_gain: float = 1.0
        self.speed: float = 1.0
        self.replay_path: Path | None = None

    def _is_port_open(self, timeout: float = 0.25) -> bool:
        try:
            with socket.create_connection((self.host, self.port), timeout=timeout):
                return True
        except OSError:
            return False

    def ensure_listener(self) -> None:
        with self._lock:
            if self._listener_thread is not None and self._listener_thread.is_alive():
                return
            self._stop_event.clear()
            self._listener_thread = threading.Thread(target=self._listen_loop, daemon=True)
            self._listener_thread.start()

    def _listen_loop(self) -> None:
        sock: socket.socket | None = None
        while not self._stop_event.is_set():
            try:
                sock = socket.create_connection((self.host, self.port), timeout=1.0)
                with self._lock:
                    self._sock = sock
                    self._connected = True
                buf = b""
                while not self._stop_event.is_set():
                    try:
                        chunk = sock.recv(16384)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        try:
                            msg = json.loads(line.decode("utf-8"))
                        except json.JSONDecodeError:
                            continue
                        kind = msg.get("kind")
                        if kind == "init":
                            with self._lock:
                                self._latest_init = msg
                        elif kind == "frame":
                            with self._lock:
                                self._latest_frame = msg
                            if self.on_telemetry is not None:
                                self.on_telemetry(msg)
            except OSError:
                with self._lock:
                    self._connected = False
                time.sleep(0.35)
            finally:
                with self._lock:
                    if self._sock is sock:
                        self._sock = None
                    self._connected = False
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                    sock = None

    def start(
        self,
        mode: str = "force",
        driver: str = "DNg100",
        proprio: bool = True,
        replay_path: Path | None = None,
    ) -> dict:
        if replay_path is None and mode not in ("force", "position", "flight", "auto_walk", "auto_fly"):
            mode = "force"
        if driver not in VALID_DRIVERS:
            driver = "DNg100"

        managed_alive = self._proc is not None and self._proc.poll() is None
        external_alive = not managed_alive and self._is_port_open()

        # Restart managed process if transitioning to/from replay mode
        if managed_alive and (replay_path is not None or self.replay_path is not None):
            self.stop()
            managed_alive = False

        if managed_alive:
            # Update live bridge parameters without cold restart
            self.send_command({"cmd": "set_mode", "mode": mode})
            self.send_command({"cmd": "set_driver", "driver": driver})
            self.send_command({"cmd": "set_proprio", "enabled": bool(proprio)})
            self.send_command({"cmd": "resume"})
            self.ensure_listener()
            return {"status": "updated", "managed": True, "mode": mode, "driver": driver, "proprio": proprio}

        if external_alive:
            self.ensure_listener()
            if replay_path is None:
                self.send_command({"cmd": "set_mode", "mode": mode})
                self.send_command({"cmd": "set_driver", "driver": driver})
                self.send_command({"cmd": "set_proprio", "enabled": bool(proprio)})
            return {"status": "attached", "managed": False, "mode": mode, "driver": driver, "proprio": proprio}

        args = [
            self.python_exe,
            str(PROJECT_DIR / "live_bridge.py"),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        if replay_path is not None:
            args.extend(["--replay", str(replay_path)])
            self.replay_path = Path(replay_path)
            self.mode = "replay"
        else:
            args.extend(["--mode", mode, "--driver", driver])
            if not proprio:
                args.append("--no-proprio")
            self.replay_path = None
            self.mode = mode
            self.driver = driver
            self.proprio = bool(proprio)

        self.paused = False
        self._latest_frame = None
        proc = subprocess.Popen(
            args,
            cwd=str(PROJECT_DIR),
            env=_base_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with self._lock:
            self._proc = proc
        threading.Thread(target=self._read_stdout, args=(proc,), daemon=True).start()
        self.ensure_listener()
        return {
            "status": "started",
            "managed": True,
            "pid": proc.pid,
            "mode": self.mode,
            "driver": self.driver,
            "proprio": self.proprio,
            "replay": str(self.replay_path) if self.replay_path else None,
        }

    def _read_stdout(self, proc: subprocess.Popen) -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            clean = line.rstrip("\r\n")
            with self._lock:
                self._logs.append(clean)
            if self.on_log is not None:
                self.on_log("[bridge] " + clean)

    def stop(self) -> bool:
        self._stop_event.set()
        stopped = False
        with self._lock:
            proc = self._proc
            self._proc = None
            self._connected = False
            self._latest_frame = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            stopped = True
        return stopped

    def send_command(self, payload: dict) -> bool:
        cmd = str(payload.get("cmd", "")).lower()
        if cmd == "pause":
            self.paused = True
        elif cmd == "resume":
            self.paused = False
        elif cmd == "set_mode" and payload.get("mode") in ("force", "position", "flight"):
            self.mode = payload["mode"]
        elif cmd == "set_driver" and payload.get("driver") in VALID_DRIVERS:
            self.driver = payload["driver"]
        elif cmd == "set_proprio":
            self.proprio = bool(payload.get("enabled", True))
        elif cmd == "set_k" and "k" in payload:
            self.k_gain = float(np.clip(float(payload["k"]), 0.0, 3.0))
        elif cmd == "set_speed" and "speed" in payload:
            self.speed = float(np.clip(float(payload["speed"]), 0.1, 4.0))

        self.ensure_listener()
        line = (json.dumps(payload) + "\n").encode("utf-8")
        with self._lock:
            sock = self._sock
        if sock is not None:
            try:
                with self._send_lock:
                    sock.sendall(line)
                return True
            except OSError:
                pass
        try:
            with socket.create_connection((self.host, self.port), timeout=1.5) as s:
                s.sendall(line)
                s.shutdown(socket.SHUT_WR)
                time.sleep(0.05)
            return True
        except OSError:
            return False

    def snapshot(self) -> dict:
        with self._lock:
            proc_alive = self._proc is not None and self._proc.poll() is None
            frame = dict(self._latest_frame) if self._latest_frame is not None else None
            logs = list(self._logs)[-15:]
            connected = self._connected
            listener_alive = self._listener_thread is not None and self._listener_thread.is_alive()
        if not connected and not proc_alive and not listener_alive:
            if self._is_port_open(timeout=0.08):
                self.ensure_listener()
                connected = True
        frame_brief = None
        if frame is not None:
            b = frame.get("brain", {})
            frame_brief = {
                "t": frame.get("t"),
                "mode": frame.get("mode"),
                "label": frame.get("label"),
                "driver": frame.get("driver"),
                "proprio": frame.get("proprio"),
                "height_cm": frame.get("height_cm"),
                "pitch_rad": frame.get("pitch_rad"),
                "roll_rad": frame.get("roll_rad"),
                "forward_cm_s": frame.get("forward_cm_s"),
                "flower_cm": frame.get("flower_cm"),
                "flowers_collected": frame.get("flowers_collected", 0),
                "contacts_dyn": frame.get("contacts_dyn"),
                "tibia_rad": frame.get("tibia_rad"),
                "spikes_per_sec": b.get("spikes_per_sec"),
                "vnc_active_frac": b.get("vnc_active_frac"),
                "DNa01_hz": b.get("DNa01_hz"),
                "DNa02_hz": b.get("DNa02_hz"),
                "DNg100_hz": b.get("DNg100_hz"),
                "DNb08_hz": b.get("DNb08_hz"),
                "MDN_hz": b.get("MDN_hz"),
                "DNp09_hz": b.get("DNp09_hz"),
                "knee_pools_hz": b.get("knee_pools_hz"),
            }
        return {
            "running": bool(proc_alive or connected),
            "managed": bool(proc_alive),
            "connected": bool(connected),
            "host": self.host,
            "port": self.port,
            "mode": self.mode,
            "driver": self.driver,
            "proprio": self.proprio,
            "paused": self.paused,
            "k_gain": self.k_gain,
            "speed": self.speed,
            "frame": frame_brief,
            "logs": logs,
        }


class KnowledgeBase:
    """Reads actual project build JSONs, anatomical maps, and graph metadata."""

    def __init__(self, project_dir: Path = PROJECT_DIR, brain_dir: Path = FLYBRAIN_ROOT):
        self.project_dir = project_dir
        self.build_dir = project_dir / "build"
        self.brain_dir = brain_dir
        self._graph_types: np.ndarray | None = None
        self._graph_super: np.ndarray | None = None

    def _ensure_graph_meta(self) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
        if self._graph_types is not None and self._graph_super is not None:
            return self._graph_types, self._graph_super
        gp = self.brain_dir / "build" / "graph.npz"
        if not gp.exists():
            gp = GRAPH
        if not gp.exists():
            return None, None
        with np.load(gp, allow_pickle=False) as g:
            self._graph_types = np.array(g["types"]).astype(str)
            self._graph_super = np.array(g["superclass"]).astype(str)
        return self._graph_types, self._graph_super

    def summarize_results(self, topic: str = "all") -> str:
        lines: list[str] = []
        v3 = _read_json(self.build_dir / "cord_v3_rhythm.json")
        ol3 = _read_json(self.build_dir / "openloop_v3_summary.json")
        v1 = _read_json(self.build_dir / "cord_rhythm.json")
        v2 = _read_json(self.build_dir / "cord_v2_rhythm.json")
        mm = _read_json(self.build_dir / "motor_map.json")
        sm = _read_json(self.build_dir / "sign_map.json")
        pm = _read_json(self.build_dir / "proprio_map.json")

        if topic in ("all", "cord_v3", "stage1") and v3:
            n_seeds = len(v3.get("model", {}).get("seeds", []))
            lines.append("[Stage 1 v3 — 1.8 ms delay + 5.0 ms syn_tau]")
            lines.append(f"  PASS by block: {v3.get('PASS')} | seeds: {v3.get('model', {}).get('seeds')}")
            for bname, b in v3.get("blocks", {}).items():
                drv = b.get("summary", {}).get("DRIVE", {})
                scr = b.get("summary", {}).get("SCRAMBLED", {})
                ver = b.get("verdicts", {})
                m1p = ver.get("m1", {}).get("drive_seeds_passing")
                m2p = ver.get("m2", {}).get("segments_passing")
                lines.append(
                    f"  - {bname}: PASS={b.get('PASS')} | DRIVE VNC={drv.get('vnc_active_fraction_mean', 0):.4f}, "
                    f"leg={drv.get('mean_rate_hz_per_leg_mn', {}).get('all', 0):.2f} Hz (M1 {m1p}/{n_seeds}, M2 {m2p}/3) "
                    f"vs SCRAMBLED VNC={scr.get('vnc_active_fraction_mean', 0):.4f}, leg={scr.get('mean_rate_hz_per_leg_mn', {}).get('all', 0):.2f} Hz"
                )
        elif topic in ("cord_v3", "stage1"):
            lines.append("build/cord_v3_rhythm.json not found yet — say 'run cord v3' to generate it.")

        if topic in ("all", "openloop_v3", "stage2") and ol3:
            ver = ol3.get("verdicts", {})
            lines.append("[Stage 2/3 — MuJoCo FlyBody + FlyBrainBio]")
            lines.append(
                f"  Overall PASS={ol3.get('PASS')} | S2={ver.get('S2', {}).get('drive_seeds_passing')}/{ver.get('S2', {}).get('drive_seeds')} | "
                f"S4={ver.get('S4', {}).get('passed')} | P1={ver.get('P1', {}).get('passed')} "
                f"(DRIVE+PROPRIO mean stand {ver.get('P1', {}).get('mean_with_s')}s vs DRIVE {ver.get('P1', {}).get('mean_without_s')}s)"
            )
            for cname, c in ol3.get("conditions", {}).items():
                lines.append(
                    f"  - {cname}: stand_s={c.get('S1_time_standing_s')} | S2={c.get('S2_seeds_passing')}/{len(c.get('seeds', []))} "
                    f"| fwd_cm={[round(x, 4) for x in c.get('S3_forward_cm', [])]}"
                )
        elif topic in ("openloop_v3", "stage2"):
            lines.append("build/openloop_v3_summary.json not found yet — say 'run openloop v3' to generate it.")

        if topic in ("all", "cord_v1") and v1:
            lines.append(f"[Stage 1 v1 stock] PASS={v1.get('PASS')}")
        if topic in ("all", "cord_v2") and v2:
            lines.append(f"[Stage 1 v2 GPU single-property] PASS={v2.get('PASS')} STRICT={v2.get('STRICT')}")

        if topic in ("all", "maps", "motor_map", "sign_map", "proprio") and (mm or sm or pm):
            lines.append("[Anatomical Maps]")
            if mm:
                bc = mm["summary"]["by_class"]
                lines.append(f"  Motor map: {mm['summary']['n_motor']} total MNs (leg={bc.get('leg')}, wing={bc.get('wing')}, neck={bc.get('neck')}, haltere={bc.get('haltere')}, abd={bc.get('abdominal')})")
            if sm:
                ss = sm["summary"]
                lines.append(f"  Sign map: {ss.get('n_measured')} measured, {ss.get('n_placeholder')} placeholder, {ss.get('n_by_construction')} by construction, {ss.get('n_unmapped')} unmapped")
            if pm:
                pc = pm["counts"]
                lines.append(f"  Proprio map: {pc.get('proprioceptors')} proprioceptors ({pc.get('by_status', {}).get('driven')} driven)")

        if topic in ("all", "rl", "autonomous"):
            rl_sum = _read_json(self.build_dir / "rl" / "autonomous_training_summary.json")
            if rl_sum:
                lines.append("[Autonomous Connectome RL — Bee-Like Foraging]")
                for tname in ("walk", "fly"):
                    tinfo = rl_sum.get(tname)
                    if isinstance(tinfo, dict):
                        bef = tinfo.get("before", {})
                        aft = tinfo.get("after", {})
                        lines.append(
                            f"  - {tname}: {tinfo.get('n_bio_neurons')} neurons, {tinfo.get('n_bio_synapses')} synapses | "
                            f"stand/hover={bef.get('mean_duration_s')}s->{aft.get('mean_duration_s')}s | "
                            f"flowers={bef.get('mean_flowers')}->{aft.get('mean_flowers')} | "
                            f"survived={aft.get('survived_full_count')}/{aft.get('episodes')}"
                        )
            elif topic in ("rl", "autonomous"):
                lines.append("No build/rl/autonomous_training_summary.json yet — say 'train autonomous walk' or 'train autonomous fly'.")

        if topic == "backroom":
            for fname in ("backroom_screen_sugar.json", "backroom_screen_shock.json"):
                d = _read_json(self.brain_dir / "build" / fname)
                if d:
                    lines.append(f"[flybrain/{fname}] pass={d.get('pass')} seeds={d.get('seeds')} mb_synapses={d.get('mb', {}).get('synapses')}")

        return "\n".join(lines) if lines else "No matching result JSONs found."

    def lookup_anatomy(self, term: str) -> str:
        t = term.strip()
        if not t:
            return self.summarize_results("maps")

        sm = _read_json(self.build_dir / "sign_map.json")
        if sm:
            exact = {k: v for k, v in sm.get("signs", {}).items() if t.lower() in k.lower()}
            if exact:
                ph = {
                    (p["actuator"] if isinstance(p, dict) else str(p))
                    for p in sm.get("placeholders", [])
                }
                rows = [f"  - {k}: sign={v:+.0f} ({'placeholder' if k in ph else 'measured/const'})" for k, v in list(exact.items())[:12]]
                return f"Joint sign matches for '{t}' ({len(exact)} matches):\n" + "\n".join(rows)

        mm = _read_json(self.build_dir / "motor_map.json")
        if mm:
            mns = [m for m in mm.get("motor_neurons", []) if t.lower() in str(m).lower()]
            if mns:
                sample = [f"  - {m.get('type')} | side={m.get('side')} | leg={m.get('leg')} | pool={m.get('pool')}" for m in mns[:10]]
                return f"Motor-map matches for '{t}' ({len(mns)} MNs):\n" + "\n".join(sample)

        types, sup = self._ensure_graph_meta()
        if types is not None and sup is not None:
            exact_idx = np.flatnonzero(np.char.lower(types.astype(str)) == t.lower())
            if len(exact_idx) == 0:
                exact_idx = np.flatnonzero(np.char.find(np.char.lower(types.astype(str)), t.lower()) >= 0)
            if len(exact_idx) > 0:
                matched_types, counts = np.unique(types[exact_idx], return_counts=True)
                pairs = sorted(zip(matched_types.tolist(), counts.tolist()), key=lambda x: -x[1])[:12]
                lines = [f"  - {name}: {cnt} neurons (superclass example: {sup[exact_idx[types[exact_idx] == name][0]]})" for name, cnt in pairs]
                return f"FlyEM graph.npz matches for '{t}' ({len(exact_idx)} total neurons):\n" + "\n".join(lines)

        return f"No exact match found for '{t}' in sign_map.json, motor_map.json, or flybrain/graph.npz."

    def explain_topic(self, text: str) -> str:
        low = text.lower()
        if "force" in low and ("position" in low or "fall" in low or "stand" in low or "walk" in low):
            return (
                "Pure connectome Force mode (`--mode force`) applies connectome motor rates directly to torque actuators with zero "
                "hand-tuned postural controller — honest benchmark: Stage 2 `openloop_v3` PASS is `False` and the fly collapses "
                "(0.15–0.17s standing under DNg100+proprio). Position mode (`--mode position`) uses MuJoCo standing position servos "
                "modulated around the standing pose so you can visually inspect connectome modulation smoothly in Unity 3D."
            )
        if "delay" in low or "tau" in low or "decay" in low or "runaway" in low or "ignition" in low:
            return (
                "With stock instantaneous synapses (0 delay, 0 decay), driving DNs ignited ~40–50% of the VNC cleanly into runaway saturation. "
                "Combining 1.8 ms conduction delay and 5.0 ms synaptic decay (`FlyBrainBio`) bounds REAL VNC activity to ~0.18–0.20 (leg MNs ~7–12 Hz), "
                "while SCRAMBLED still ignites to ~0.46–0.48 (~45–50 Hz). However, bilateral anti-phase M2 remains 0/3."
            )
        if "filter" in low or "double" in low:
            return (
                "In `body/mujoco_body.py`, `activation_filter=False` is now the default (`na=0`), avoiding the earlier conflict where MuJoCo's native "
                "7–10 ms actuator filter filtered signals a second time after `body/coupling.py`'s 20 ms neural exponential filter."
            )
        if "t3" in low or "coxa" in low or "drift" in low:
            return (
                "Passive gravity (0.966 dyn) combined with off-pose joint `springref` causes zero-control T3 coxa flexion (-0.10 to -0.24 rad) in force mode; "
                "diagnostic exclusion of T3 coxa/femur/claw collision pairs confirmed it is passive gravity/springref rather than ground contact artifact."
            )
        if "bee" in low or "autonomous" in low or "foraging" in low or "nectar" in low or "ppo" in low:
            return (
                "Autonomous modes (`auto_walk` and `auto_fly`) run a Connectome-Constrained Recurrent Neural Brain "
                "(`ConnectomeBrainPolicy`: 1,122 real FlyEM neurons & 13,816 Dale's-law signed synapses) trained via PPO "
                "in MuJoCo (`body/foraging_env.py`) on bee-like 3D flower nectar foraging — zero hardcoded CPG gaits in `auto_walk` "
                "and strictly zero external `qfrc_applied` lift/attitude torques in `auto_fly`."
            )
        if "fly" in low or "flight" in low or "wing" in low or "take off" in low or "takeoff" in low:
            return (
                "Yes — `--mode flight` (`body/flight.py`) activates MuJoCo's ellipsoid wing aerodynamics "
                "(`fluidcoef=[1.0, 0.5, 1.5, 1.7, 1.0]`) and drives all 6 wing actuators via `flybody`'s `WingBeatPatternGenerator` (~210–330 Hz), "
                "with rotational haltere stabilization (`qfrc_applied[0:3]` linear lift stays strictly 0: vertical lift is 100% aerodynamic) "
                "modulated by `FlyBrainBio` wing motor neurons and DNs (`DNg100` lift, `DNa01`/`DNa02` steering). Say 'start flying' to take off!"
            )
        if "unity" in low or "license" in low or "exe" in low:
            return (
                "The Unity 6 (`6000.4.10f1`) 3D visualizer lives at `C:\\FruitFlyAI\\unity_fly_viz` and streams 68 bodies + brain telemetry over "
                "tcp://127.0.0.1:8766. Both Runtime and Editor+Runtime C# compiles passed with Unity 6 Roslyn (`csc.dll`), while headless `Unity.exe -batchmode` "
                "returned exit 198 because no Unity Editor license is activated on this machine yet — sign into Unity Hub once, open the project, and press Play."
            )
        return self.summarize_results("all")


def _extract_driver(low: str) -> str | None:
    if re.search(r"\b(nodrive|no[- ]drive|no\s+driver)\b", low):
        return "NODRIVE"
    has_100 = "dng100" in low
    has_b08 = "dnb08" in low
    has_a01 = "dna01" in low
    has_a02 = "dna02" in low
    if has_100 and has_b08:
        return "DNg100+DNb08"
    if has_a01 or has_a02 or "steer" in low:
        return "DNa01+DNa02"
    if has_100 or "forward walk" in low:
        return "DNg100"
    return None


def _extract_seeds(low: str) -> list[int] | None:
    m = re.search(r"\bseeds?\s*[:=]?\s*([0-9][0-9,\s]*)", low)
    if not m:
        return None
    nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
    return nums if nums else None


def _extract_seconds(low: str) -> float | None:
    m = re.search(r"(?:for\s+)?(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", low)
    if not m:
        return None
    return float(np.clip(float(m.group(1)), 0.1, 30.0))


def parse_intent(text: str, context: dict | None = None) -> dict:
    """Pure offline deterministic intent + parameter parser."""
    ctx = context or {}
    raw = text.strip()
    low = raw.lower()
    slots: dict = {}

    # Shared parameter extraction
    if re.search(r"\bauto[_ -]?fly\b|\bautonomous\s+(flight|fly|flying)\b|\b(fly|forag\w*)\s+like\s+a\s+bee\b|\bbee[- ]?fly\b", low):
        slots["mode"] = "auto_fly"
    elif re.search(r"\bauto[_ -]?walk\b|\bautonomous\s+walk(ing)?\b|\bbee[- ]?walk\b|\bbehave\s+like\s+a\s+bee\b|\bbee[- ]?foraging\b", low):
        slots["mode"] = "auto_walk"
    elif re.search(r"\bflight(\s+(mode|assist))?\b|\b(start\s+flying|take\s*off|takeoff|fly\s+mode|wings)\b", low):
        slots["mode"] = "flight"
    elif re.search(r"\bposition(\s+(mode|assist|servo))?\b|\bstanding\s+(mode|assist|servo)\b", low):
        slots["mode"] = "position"
    elif re.search(r"\bforce(\s+mode)?\b|\bpure\s+connectome\b", low):
        slots["mode"] = "force"
    elif re.search(r"\breplay\b", low):
        slots["mode"] = "replay"

    drv = _extract_driver(low)
    if drv:
        slots["driver"] = drv

    if re.search(r"\b(no|without|disable|off)\s+proprio(ception)?\b", low):
        slots["proprio"] = False
    elif re.search(r"\b(with|enable|on)\s+proprio(ception)?\b", low):
        slots["proprio"] = True

    mk = re.search(r"\b(?:gain\s+)?k\s*(?:=|to|at)?\s*(\d+(?:\.\d+)?)", low)
    if mk:
        slots["k_gain"] = float(mk.group(1))

    msp = re.search(r"\bspeed\s*(?:=|to|at)?\s*(\d+(?:\.\d+)?)x?\b|\b(\d+(?:\.\d+)?)x\s*speed\b", low)
    if msp:
        slots["speed"] = float(msp.group(1) or msp.group(2))

    seeds = _extract_seeds(low)
    if seeds:
        slots["seeds"] = seeds

    secs = _extract_seconds(low)
    if secs:
        slots["seconds"] = secs

    # Intents ordered from specific actions to general queries
    if low in ("help", "?", "commands", "menu") or re.search(r"\b(what can you do|show commands|help menu)\b", low):
        return {"intent": "help", "slots": slots, "raw": raw}

    if low in ("hi", "hello", "hey") or re.match(r"^(hi|hello|hey)\b", low) and len(low.split()) <= 3:
        return {"intent": "greeting", "slots": slots, "raw": raw}

    # Stop job / bridge
    if re.search(r"\b(stop|kill|cancel|abort|terminate)\b", low):
        if "bridge" in low or "stream" in low or ("sim" in low and ctx.get("last_target") == "bridge" and "job" not in low):
            return {"intent": "stop_bridge", "slots": slots, "raw": raw}
        m_id = re.search(r"(?:job|task|#)\s*(\d+)", low)
        if m_id:
            slots["job_ref"] = int(m_id.group(1))
        if any(w in low for w in ("job", "task", "run", "test", "experiment", "all", "it", "that")):
            return {"intent": "stop_job", "slots": slots, "raw": raw}
        if ctx.get("last_target") == "bridge":
            return {"intent": "stop_bridge", "slots": slots, "raw": raw}
        return {"intent": "stop_job", "slots": slots, "raw": raw}

    # Bridge transport controls
    if re.search(r"\bpause\b", low):
        slots["bridge_cmd"] = "pause"
        return {"intent": "bridge_control", "slots": slots, "raw": raw}
    if re.search(r"\b(resume|unpause|continue)\b", low):
        slots["bridge_cmd"] = "resume"
        return {"intent": "bridge_control", "slots": slots, "raw": raw}
    if re.search(r"\b(reset|restart)\b", low) and ("fly" in low or "bridge" in low or "sim" in low or len(low.split()) <= 2):
        slots["bridge_cmd"] = "reset"
        return {"intent": "bridge_control", "slots": slots, "raw": raw}

    if re.search(r"\btrain\b", low) and any(
        w in low for w in ("brain", "autonomous", "bee", "forag", "ppo", "rl", "walk", "fly")
    ):
        if "fly" in low and "walk" not in low:
            slots["rl_task"] = "fly"
        elif "walk" in low and "fly" not in low:
            slots["rl_task"] = "walk"
        else:
            slots["rl_task"] = "both"
        msteps = re.search(r"\b(\d{4,6})\s*steps?\b", low)
        if msteps:
            slots["rl_steps"] = int(np.clip(int(msteps.group(1)), 2048, 250000))
        return {"intent": "train_autonomous", "slots": slots, "raw": raw}

    if re.search(r"\b(start|launch|boot|stream|replay|run)\b", low) and any(
        w in low for w in ("bridge", "stream", "live", "replay", "fly", "flying", "flight", "take off", "takeoff", "simulation", "autonomous", "bee", "foraging", "auto_walk", "auto_fly")
    ) and not any(w in low for w in ("openloop", "open-loop", "open loop", "rhythm", "cord", "unity", "dashboard", "test", "diagnostic", "flybody")):
        if slots.get("mode") not in ("auto_walk", "auto_fly") and any(w in low for w in ("flying", "flight", "take off", "takeoff")):
            slots["mode"] = "flight"
        return {"intent": "start_bridge", "slots": slots, "raw": raw}

    if slots.get("mode") in ("auto_walk", "auto_fly") and not any(w in low for w in ("why", "explain", "what is", "how ")):
        return {"intent": "start_bridge", "slots": slots, "raw": raw}

    if re.search(r"\b(fly\s+now|take\s*off|make.*fly|start\s+flying|can\s+.*fly)\b", low) and "how " not in low and "explain" not in low:
        if low.strip().startswith("can ") and "?" in low:
            return {"intent": "explain_science", "slots": slots, "raw": raw}
        slots["mode"] = "flight"
        return {"intent": "start_bridge", "slots": slots, "raw": raw}

    if re.search(r"\bland\b|\bstop\s+flying\b", low):
        slots["mode"] = "position"
        slots["bridge_cmd"] = "set_mode"
        return {"intent": "bridge_control", "slots": slots, "raw": raw}

    if "mode" in slots and any(w in low for w in ("switch", "set", "change", "use", "bridge", "mode")):
        slots["bridge_cmd"] = "set_mode"
        return {"intent": "bridge_control", "slots": slots, "raw": raw}

    if "driver" in slots and (
        any(w in low for w in ("switch", "set", "change", "drive", "use"))
        or len(low.split()) <= 2
    ) and "openloop" not in low and "cord" not in low and "explain" not in low and "how many" not in low:
        slots["bridge_cmd"] = "set_driver"
        return {"intent": "bridge_control", "slots": slots, "raw": raw}

    if "proprio" in slots and any(w in low for w in ("enable", "disable", "turn", "set", "proprio")):
        slots["bridge_cmd"] = "set_proprio"
        return {"intent": "bridge_control", "slots": slots, "raw": raw}

    if "k_gain" in slots or "speed" in slots:
        slots["bridge_cmd"] = "set_params"
        return {"intent": "bridge_control", "slots": slots, "raw": raw}

    if re.search(r"\b(learning\s*rate|live\s*lr|lr\s*status|training\s*(progress|rate|status|chart|curve))\b", low):
        return {"intent": "rl_live_status", "slots": slots, "raw": raw}

    # Live telemetry snapshot
    if any(w in low for w in ("telemetry", "live status", "bridge status", "fly status", "what is the fly doing", "spike rate", "height right now")):
        return {"intent": "telemetry_status", "slots": slots, "raw": raw}

    # Job status & logs
    if re.search(r"\b(job|task|background)\s*(status|list|logs?)?\b", low) and any(w in low for w in ("status", "list", "log", "tail", "running", "show")):
        m_id = re.search(r"(?:job|task|#)\s*(\d+)", low)
        if m_id:
            slots["job_ref"] = int(m_id.group(1))
        intent = "job_log" if "log" in low or "tail" in low or "output" in low else "job_status"
        return {"intent": intent, "slots": slots, "raw": raw}

    # Unity commands
    if "unity" in low or "mesh" in low:
        if any(w in low for w in ("export", "rebuild", "assets", "binary")):
            slots["unity_action"] = "export"
        elif any(w in low for w in ("open", "launch", "start", "run", "play")):
            slots["unity_action"] = "launch"
        elif any(w in low for w in ("license", "why", "explain", "exe")):
            return {"intent": "explain_science", "slots": slots, "raw": raw}
        else:
            slots["unity_action"] = "status"
        return {"intent": "unity_action", "slots": slots, "raw": raw}

    if "dashboard" in low and any(w in low for w in ("open", "launch", "start", "run")):
        return {"intent": "open_dashboard", "slots": slots, "raw": raw}

    # Pytest suites
    if re.search(r"\b(pytest|unit\s*tests?|test\s*suite|run\s+tests?)\b", low):
        if "flybrain" in low:
            slots["test_suite"] = "flybrain"
        elif "fast" in low:
            slots["test_suite"] = "fast_brain"
        elif "bridge" in low:
            slots["test_suite"] = "live_bridge"
        elif "doc" in low:
            slots["test_suite"] = "docs"
        elif "chat" in low:
            slots["test_suite"] = "chatbot"
        elif "mujoco" in low or "body" in low:
            slots["test_suite"] = "mujoco"
        elif "autonomous" in low or "auto" in low or "rl" in low:
            slots["test_suite"] = "autonomous"
        else:
            slots["test_suite"] = "all"
        return {"intent": "run_tests", "slots": slots, "raw": raw}

    # Stage 1 v3 & Stage 2/3 Openloop runs
    if re.search(r"\b(run|start|execute|launch)\b", low) and any(w in low for w in ("openloop", "open-loop", "open loop", "stage 2")):
        conds = [c for c in VALID_OPENLOOP_CONDITIONS if c.lower() in low]
        if conds:
            slots["conditions"] = conds
        slots["device"] = "fast" if ("stock" in low or "fast" in low) else "bio"
        return {"intent": "run_openloop", "slots": slots, "raw": raw}

    if re.search(r"\b(run|start|execute|launch)\b", low) and any(w in low for w in ("cord v3", "rhythm v3", "stage 1 v3", "delay decay", "rhythm_v3")):
        return {"intent": "run_cord_v3", "slots": slots, "raw": raw}

    # Diagnostics
    if re.search(r"\b(run|verify|diagnose|check|compare|inspect)\b", low) and any(
        k in low for k in ("coupling", "sign", "rate window", "neural command", "stability", "timing", "long closed", "flybody", "diagnostic")
    ) and not any(w in low for w in ("how many", "for ", "sign_map", "femur_", "tibia_", "coxa_", "tarsus_")):
        if "all" in low and "diagnostic" in low:
            slots["diagnostic"] = "all"
        elif "coupling" in low or "sign" in low:
            slots["diagnostic"] = "coupling"
        elif "rate window" in low or "window" in low:
            slots["diagnostic"] = "rate_windows"
        elif "neural command" in low or "command" in low:
            slots["diagnostic"] = "neural_commands"
        elif "stability" in low:
            slots["diagnostic"] = "stability"
        elif "timing" in low:
            slots["diagnostic"] = "timing_matched"
        elif "long" in low:
            slots["diagnostic"] = "long_closed_loop"
        elif "flybody" in low:
            slots["diagnostic"] = "flybody"
        else:
            slots["diagnostic"] = "all"
        return {"intent": "run_diagnostic", "slots": slots, "raw": raw}

    # Anatomy & map queries
    m_anat = re.search(r"(?:how many|look\s*up|find|inspect|signs?\s+(?:of|for)|neurons?\s+(?:of|for)|pools?\s+for)\s+([A-Za-z0-9_+:-]+)", raw, re.I)
    if m_anat or re.search(r"\b(femur_|tibia_|coxa_|tarsus_|dng100|dna01|dna02|dnb08|mdn|dnp09)\b", low) and any(
        w in low for w in ("how many", "count", "lookup", "look up", "find", "sign", "neuron", "pool")
    ):
        term = m_anat.group(1) if m_anat else next(
            (w for w in raw.replace("?", "").split() if any(k in w.lower() for k in ("dn", "mdn", "femur", "tibia", "coxa", "tarsus"))),
            "",
        )
        if term.lower() not in ("neurons", "motor", "pools", "joints", "signs"):
            slots["anatomy_term"] = term
            return {"intent": "inspect_anatomy", "slots": slots, "raw": raw}

    # Explanations & science Q&A
    if any(w in low for w in ("why", "explain", "difference", "what is", "how does")) and any(
        k in low for k in ("force", "position", "delay", "decay", "tau", "runaway", "ignition", "filter", "double", "t3", "coxa", "drift", "unity", "license", "bee", "autonomous", "foraging", "rl", "ppo")
    ):
        return {"intent": "explain_science", "slots": slots, "raw": raw}

    # Results summary
    if any(w in low for w in ("result", "summary", "summarize", "milestone", "status", "did stage", "how did", "pass", "score", "inspect", "map", "backroom")):
        if "rl" in low or "autonomous" in low or "foraging" in low or "bee" in low:
            slots["topic"] = "rl"
        elif "cord v3" in low or "stage 1 v3" in low or "rhythm v3" in low:
            slots["topic"] = "cord_v3"
        elif "openloop" in low or "open loop" in low or "stage 2" in low:
            slots["topic"] = "openloop_v3"
        elif "v2" in low:
            slots["topic"] = "cord_v2"
        elif "v1" in low or "stage 1" in low:
            slots["topic"] = "cord_v1"
        elif "backroom" in low or "sugar" in low or "shock" in low:
            slots["topic"] = "backroom"
        elif "map" in low or "motor" in low or "proprio" in low or "sign" in low:
            slots["topic"] = "maps"
        else:
            slots["topic"] = "all"
        return {"intent": "results_summary", "slots": slots, "raw": raw}

    return {"intent": "fallback", "slots": slots, "raw": raw}


class FruitFlyChatbot:
    """Offline task-executing chatbot orchestrating FruitFlyAI tools & telemetry."""

    def __init__(
        self,
        bridge: BridgeController | None = None,
        jobs: JobManager | None = None,
        kb: KnowledgeBase | None = None,
    ):
        self.bridge = bridge or BridgeController()
        self.jobs = jobs or JobManager()
        self.kb = kb or KnowledgeBase()
        self.context: dict = {"last_target": None, "history": []}

    def close(self) -> None:
        self.jobs.stop_all()
        self.bridge.stop()

    def _help_text(self) -> str:
        return (
            "FruitFlyAI Offline Task Chatbot — commands you can type naturally:\n"
            "• Live Bridge & Unity Streaming:\n"
            "    - 'start bridge in force mode' / 'start bridge in position mode with DNa01+DNa02'\n"
            "    - 'start flying' / 'behave like a bee' / 'start autonomous walk' / 'start autonomous flight'\n"
            "    - 'train brain walk' / 'train brain fly' / 'show rl results'\n"
            "    - 'pause' / 'resume' / 'reset fly' / 'stop bridge'\n"
            "    - 'switch to position mode' / 'drive DNg100+DNb08' / 'disable proprio'\n"
            "    - 'set k to 1.5' / 'set speed 2x' / 'telemetry status'\n"
            "• Experiments & Diagnostics (async background jobs):\n"
            "    - 'run verify coupling signs' / 'diagnose rate windows' / 'compare stability'\n"
            "    - 'run openloop DNg100 for 2s seed 0' / 'run cord v3 seeds 0 1'\n"
            "    - 'run pytest' / 'run fast brain tests' / 'run flybrain tests'\n"
            "    - 'job status' / 'show job log' / 'stop job'\n"
            "• Scientific Results & Connectome Lookups:\n"
            "    - 'show results' / 'summarize cord v3' / 'summarize openloop v3' / 'show maps'\n"
            "    - 'how many DNg100 neurons' / 'check sign for femur_T1_left'\n"
            "    - 'why does pure force fall?' / 'explain double filter fix'\n"
            "• Unity 3D & Dashboard:\n"
            "    - 'unity status' / 'export unity meshes' / 'launch unity' / 'open dashboard'"
        )

    def handle(self, text: str) -> dict:
        parsed = parse_intent(text, self.context)
        intent = parsed["intent"]
        slots = parsed["slots"]
        actions: list[dict] = []
        ok = True

        if intent == "help":
            reply = self._help_text()
        elif intent == "greeting":
            snap = self.bridge.snapshot()
            active = len(self.jobs.active_jobs())
            reply = (
                f"Ready! Bridge is {'ONLINE (' + snap['mode'] + ' / ' + snap['driver'] + ')' if snap['running'] else 'OFFLINE'}, "
                f"active background jobs: {active}. Type a task (e.g., 'start bridge in position mode', 'show results', 'run sign check') or 'help'."
            )
        elif intent == "start_bridge":
            mode = slots.get("mode", self.bridge.mode if self.bridge.mode in ("force", "position", "flight", "auto_walk", "auto_fly") else "force")
            driver = slots.get("driver", self.bridge.driver)
            proprio = slots.get("proprio", self.bridge.proprio)
            replay_path = None
            if mode == "replay":
                replay_path = BUILD_DIR / "openloop_DRIVE+PROPRIO_0.npz"
                if not replay_path.exists():
                    cands = sorted(BUILD_DIR.glob("openloop_*.npz"))
                    replay_path = cands[0] if cands else None
                if replay_path is None:
                    ok = False
                    reply = "No `build/openloop_*.npz` recording exists yet — run `run openloop` first."
                    return self._finish(text, intent, ok, reply, actions)
            info = self.bridge.start(mode=mode, driver=driver, proprio=proprio, replay_path=replay_path)
            self.context["last_target"] = "bridge"
            actions.append({"type": "bridge", **info})
            if replay_path:
                reply = f"Live Bridge {info['status']} on tcp://{self.bridge.host}:{self.bridge.port} replaying `{replay_path.name}`."
            else:
                if mode == "flight":
                    mode_note = "wing-drive + WBPG MuJoCo ellipsoid aerodynamics (~270 Hz takeoff & cruise)"
                elif mode == "auto_walk":
                    mode_note = "Autonomous Connectome RL bee-walk foraging (pure force, 3D flowers)"
                elif mode == "auto_fly":
                    mode_note = "Autonomous Connectome RL bee-flight foraging (pure wing aerodynamics, zero qfrc_applied)"
                elif mode == "force":
                    mode_note = "pure untuned connectome (zero hand-tuned controller)"
                else:
                    mode_note = "standing position-servo assist"
                reply = (
                    f"Live Bridge {info['status']} on tcp://{self.bridge.host}:{self.bridge.port} "
                    f"(mode=`{mode}` [{mode_note}], driver=`{driver}`, proprio={proprio})."
                )
        elif intent == "stop_bridge":
            stopped = self.bridge.stop()
            actions.append({"type": "bridge", "status": "stopped"})
            reply = "Stopped Live Bridge." if stopped else "Managed Live Bridge was not running (listener disconnected)."
        elif intent == "bridge_control":
            bcmd = slots.get("bridge_cmd")
            sent_any = False
            notes: list[str] = []
            if bcmd in ("pause", "resume", "reset"):
                sent_any = self.bridge.send_command({"cmd": bcmd})
                notes.append(f"cmd={bcmd}")
            else:
                if "mode" in slots:
                    ok_m = self.bridge.send_command({"cmd": "set_mode", "mode": slots["mode"]})
                    sent_any = sent_any or ok_m
                    notes.append(f"mode={slots['mode']}")
                if "driver" in slots:
                    ok_d = self.bridge.send_command({"cmd": "set_driver", "driver": slots["driver"]})
                    sent_any = sent_any or ok_d
                    notes.append(f"driver={slots['driver']}")
                if "proprio" in slots:
                    ok_p = self.bridge.send_command({"cmd": "set_proprio", "enabled": slots["proprio"]})
                    sent_any = sent_any or ok_p
                    notes.append(f"proprio={slots['proprio']}")
                if "k_gain" in slots:
                    ok_k = self.bridge.send_command({"cmd": "set_k", "k": slots["k_gain"]})
                    sent_any = sent_any or ok_k
                    notes.append(f"K={slots['k_gain']}")
                if "speed" in slots:
                    ok_s = self.bridge.send_command({"cmd": "set_speed", "speed": slots["speed"]})
                    sent_any = sent_any or ok_s
                    notes.append(f"speed={slots['speed']}x")
            self.context["last_target"] = "bridge"
            actions.append({"type": "bridge_cmd", "sent": sent_any, "notes": notes})
            if sent_any:
                reply = f"Applied to live bridge: {', '.join(notes)}."
            else:
                reply = f"Bridge offline on tcp://{self.bridge.host}:{self.bridge.port}; saved preferences ({', '.join(notes)}). Say 'start bridge' to stream."
        elif intent == "telemetry_status":
            snap = self.bridge.snapshot()
            fr = snap["frame"]
            if not snap["running"]:
                reply = f"Bridge is currently OFFLINE (default next run: mode={snap['mode']}, driver={snap['driver']}, proprio={snap['proprio']}). Say 'start bridge' to stream live frames."
            elif fr is None:
                reply = f"Bridge is running (mode={snap['mode']}, driver={snap['driver']}), waiting for first frame from FlyBrainBio..."
            else:
                reply = (
                    f"[Live Telemetry t={fr['t']:.2f}s | {fr['mode']} | driver={fr['driver']}]\n"
                    f"  Body: height={fr['height_cm']:.4f} cm, fwd={fr['forward_cm_s']:+.3f} cm/s, "
                    f"pitch={fr['pitch_rad']:+.3f} rad, roll={fr['roll_rad']:+.3f} rad\n"
                    f"  Contacts (T1L..T3R dyn): {fr['contacts_dyn']}\n"
                    f"  Brain: spikes={fr['spikes_per_sec']:.0f}/s, VNC active={fr['vnc_active_frac']*100:.1f}%, "
                    f"DNg100={fr['DNg100_hz']} Hz, DNa01={fr['DNa01_hz']} Hz, DNa02={fr['DNa02_hz']} Hz, MDN={fr['MDN_hz']} Hz"
                )
        elif intent == "train_autonomous":
            rl_task = slots.get("rl_task", "both")
            rl_steps = int(slots.get("rl_steps", 45))
            fresh = any(w in text.lower() for w in ("scratch", "fresh", "reset"))
            args = [str(PROJECT_DIR / "train_autonomous.py"), "--task", rl_task, "--steps", str(rl_steps), "--workers", "8"]
            if not fresh:
                args.append("--resume")
            lbl = f"Autonomous Connectome RL ({rl_task}, {rl_steps} iters, {'fresh' if fresh else 'resume'})"
            j = self.jobs.start(lbl, args)
            self.context["last_target"] = "job"
            actions.append({"type": "job_started", "job_id": j.job_id, "label": lbl})
            reply = f"Started Job #{j.job_id}: {lbl} -> watch live Learning Rate in the sidebar or type 'live lr'."
        elif intent == "rl_live_status":
            live = _read_json(BUILD_DIR / "rl" / "live_training_status.json")
            if live:
                state_tag = "RUNNING" if live.get("running") else "IDLE (last completed run)"
                reply = (
                    f"[Live RL Status: {state_tag} | task={live.get('task')}]\n"
                    f"  Iteration: {live.get('iter')}/{live.get('total_iters')} | Steps: {live.get('steps')} | Elapsed: {live.get('elapsed_s')}s\n"
                    f"  Live Learning Rate (lr): {live.get('lr')} | Exploration Scale (sigma): {live.get('sigma_scale')}\n"
                    f"  Return: {live.get('eval_ret')} (Best: {live.get('best_ret')}) | Duration: {live.get('eval_s')}s | Flowers: {live.get('flowers')}"
                )
            else:
                reply = "No RL training run has logged live LR telemetry yet. Say 'train brain fly' to start and monitor live learning rate."
        elif intent == "run_diagnostic":
            key = slots.get("diagnostic", "coupling")
            if key == "all":
                started = []
                for k in ("coupling", "rate_windows", "neural_commands", "stability"):
                    lbl, rel = DIAGNOSTIC_SCRIPTS[k]
                    j = self.jobs.start(lbl, [str((PROJECT_DIR / rel).resolve())])
                    started.append(f"#{j.job_id} ({lbl})")
                self.context["last_target"] = "job"
                actions.append({"type": "job_started", "count": len(started)})
                reply = "Started 4 diagnostics in background: " + ", ".join(started) + ". Ask 'job status' anytime."
            else:
                lbl, rel = DIAGNOSTIC_SCRIPTS[key]
                j = self.jobs.start(lbl, [str((PROJECT_DIR / rel).resolve())])
                self.context["last_target"] = "job"
                actions.append({"type": "job_started", "job_id": j.job_id, "label": lbl})
                reply = f"Started Job #{j.job_id}: {lbl} (`{rel}`). Say 'job status' or 'show job log #{j.job_id}' to view output."
        elif intent == "run_openloop":
            device = slots.get("device", "bio")
            driver = slots.get("driver", "DNg100")
            seconds = slots.get("seconds", 1.0)
            seeds = slots.get("seeds", [0])
            conds = slots.get("conditions", list(VALID_OPENLOOP_CONDITIONS))
            summary_out = BUILD_DIR / f"openloop_chat_{device}_{driver.replace('+', '_')}.json"
            args = [
                "-m", "body.openloop",
                "--device", device,
                "--driver", driver,
                "--seconds", str(seconds),
                "--seeds", *(str(s) for s in seeds),
                "--conditions", *conds,
                "--no-video",
                "--summary-out", str(summary_out),
            ]
            lbl = f"Stage 2 OpenLoop ({device}, {driver}, {seconds}s)"
            j = self.jobs.start(lbl, args)
            self.context["last_target"] = "job"
            actions.append({"type": "job_started", "job_id": j.job_id, "label": lbl})
            reply = f"Started Job #{j.job_id}: {lbl} across seeds={seeds} -> `{summary_out.name}`."
        elif intent == "run_cord_v3":
            seeds = slots.get("seeds", [0, 1])
            args = ["-m", "cord.rhythm_v3", "--seeds", *(str(s) for s in seeds)]
            lbl = f"Stage 1 v3 delay+decay (seeds={seeds})"
            j = self.jobs.start(lbl, args)
            self.context["last_target"] = "job"
            actions.append({"type": "job_started", "job_id": j.job_id, "label": lbl})
            reply = f"Started Job #{j.job_id}: {lbl} -> `build/cord_v3_rhythm.json`."
        elif intent == "run_tests":
            suite = slots.get("test_suite", "all")
            if suite == "flybrain":
                args = ["-m", "pytest", "-q", "test_flysim_state.py", "test_flysim_gpu.py", "test_mushroom.py", "test_olfaction.py", "test_plume.py", "test_plume_fly.py", "test_mb_sides.py", "test_calibration.py"]
                cwd = FLYBRAIN_ROOT
                lbl = "flybrain pytest suite"
            elif suite == "fast_brain":
                args = ["-m", "pytest", "-q", "tests/test_fast_brain.py"]
                cwd = PROJECT_DIR
                lbl = "pytest tests/test_fast_brain.py"
            elif suite == "live_bridge":
                args = ["-m", "pytest", "-q", "tests/test_live_bridge.py"]
                cwd = PROJECT_DIR
                lbl = "pytest tests/test_live_bridge.py"
            elif suite == "docs":
                args = ["-m", "pytest", "-q", "tests/test_docs.py"]
                cwd = PROJECT_DIR
                lbl = "pytest tests/test_docs.py"
            elif suite == "chatbot":
                args = ["-m", "pytest", "-q", "tests/test_chatbot.py"]
                cwd = PROJECT_DIR
                lbl = "pytest tests/test_chatbot.py"
            elif suite == "mujoco":
                args = ["-m", "pytest", "-q", "tests/test_mujoco_body.py"]
                cwd = PROJECT_DIR
                lbl = "pytest tests/test_mujoco_body.py"
            elif suite == "autonomous":
                args = ["-m", "pytest", "-q", "tests/test_autonomous.py"]
                cwd = PROJECT_DIR
                lbl = "pytest tests/test_autonomous.py"
            else:
                args = ["-m", "pytest", "-q", "tests/"]
                cwd = PROJECT_DIR
                lbl = "therealfly full pytest suite"
            j = self.jobs.start(lbl, args, cwd=cwd)
            self.context["last_target"] = "job"
            actions.append({"type": "job_started", "job_id": j.job_id, "label": lbl})
            reply = f"Started Job #{j.job_id}: {lbl}."
        elif intent == "job_status":
            jobs = self.jobs.list_jobs()
            if not jobs:
                reply = "No background jobs have been started in this session."
            else:
                rows = [
                    f"  - #{j['job_id']} [{j['status']}] {j['label']} ({j['elapsed_s']}s"
                    + (f", rc={j['returncode']}" if j["returncode"] is not None else "")
                    + ")"
                    for j in jobs[-8:]
                ]
                reply = "Background jobs:\n" + "\n".join(rows)
        elif intent == "job_log":
            j = self.jobs.get_job(slots.get("job_ref"))
            if j is None:
                reply = "No matching job found."
            else:
                d = j.to_dict(tail=25)
                body = "\n".join(d["tail"]) if d["tail"] else "(no output yet)"
                reply = f"Job #{d['job_id']} [{d['status']}] {d['label']} ({d['elapsed_s']}s):\n{body}"
        elif intent == "stop_job":
            j = self.jobs.stop_job(slots.get("job_ref"))
            if j is None:
                reply = "No running background job matched to stop."
            else:
                actions.append({"type": "job_stopped", "job_id": j.job_id})
                reply = f"Terminated Job #{j.job_id}: {j.label}."
        elif intent == "unity_action":
            uact = slots.get("unity_action", "status")
            if uact == "export":
                out_dir = UNITY_DIR / "Assets" / "StreamingAssets"
                j = self.jobs.start("Export Unity meshes", [str(PROJECT_DIR / "live_bridge.py"), "--export-unity", str(out_dir)])
                actions.append({"type": "job_started", "job_id": j.job_id})
                reply = f"Started Job #{j.job_id}: exporting compiled MuJoCo meshes to `{out_dir}`."
            elif uact == "launch":
                if UNITY_EXE.exists():
                    subprocess.Popen([str(UNITY_EXE)], cwd=str(UNITY_EXE.parent))
                    actions.append({"type": "unity_launched", "target": str(UNITY_EXE)})
                    reply = f"Launched standalone Unity 3D player: `{UNITY_EXE}`."
                elif UNITY_DIR.exists() and UNITY_EDITOR.exists():
                    subprocess.Popen([str(UNITY_EDITOR), "-projectPath", str(UNITY_DIR)])
                    actions.append({"type": "unity_launched", "target": str(UNITY_DIR)})
                    reply = f"Launched Unity 6 Editor on `{UNITY_DIR}` (ensure you are signed into Unity Hub, then press Play)."
                else:
                    ok = False
                    reply = f"Unity Editor/player not found for `{UNITY_DIR}`."
            else:
                scene_ok = (UNITY_DIR / "Assets" / "StreamingAssets" / "fly_scene.json").exists()
                bin_p = UNITY_DIR / "Assets" / "StreamingAssets" / "fly_meshes.bin"
                bin_mb = round(bin_p.stat().st_size / (1024 * 1024), 2) if bin_p.exists() else 0.0
                reply = (
                    f"Unity 6 project: `{UNITY_DIR}` | built player `.exe`: {UNITY_EXE.exists()} | "
                    f"StreamingAssets scene={scene_ok}, fly_meshes.bin={bin_mb} MiB. "
                    f"To build `.exe`, sign into Unity Hub, open `{UNITY_DIR}`, and click `FruitFlyAI/Build Windows x64 Player`."
                )
        elif intent == "open_dashboard":
            subprocess.Popen([sys.executable, str(PROJECT_DIR / "fruitflyai_dashboard_v2.py")], cwd=str(PROJECT_DIR), env=_base_env())
            actions.append({"type": "dashboard_opened"})
            reply = "Launched `fruitflyai_dashboard_v2.py` in a separate desktop window."
        elif intent == "results_summary":
            reply = self.kb.summarize_results(slots.get("topic", "all"))
        elif intent == "inspect_anatomy":
            reply = self.kb.lookup_anatomy(slots.get("anatomy_term", ""))
        elif intent == "explain_science":
            reply = self.kb.explain_topic(text)
        else:
            ok = False
            reply = (
                "I didn't recognize a specific task in that message (offline deterministic mode). "
                "Try: 'start bridge in position mode', 'drive DNa01+DNa02', 'telemetry status', "
                "'run sign check', 'run openloop DNg100 for 2s', 'show results', or 'help'."
            )

        return self._finish(text, intent, ok, reply, actions)

    def _finish(self, text: str, intent: str, ok: bool, reply: str, actions: list[dict]) -> dict:
        self.context["history"].append({"user": text, "intent": intent, "ok": ok})
        self.context["history"] = self.context["history"][-20:]
        return {
            "ok": ok,
            "intent": intent,
            "reply": reply,
            "actions": actions,
            "state": self.full_state(),
        }

    def full_state(self) -> dict:
        return {
            "bridge": self.bridge.snapshot(),
            "jobs": self.jobs.list_jobs(),
            "rl_live": _read_json(BUILD_DIR / "rl" / "live_training_status.json"),
        }


_WEB_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>FruitFlyAI — Offline Task Chatbot</title>
<style>
  :root { --bg:#09111f; --panel:#111d30; --panel2:#16263b; --line:#27405e; --text:#edf4ff; --muted:#9bb0cc; --cyan:#65d9f2; --green:#7ee0ae; --amber:#f5c46b; --red:#ff8585; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:'Segoe UI',system-ui,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }
  header { padding:12px 20px; background:var(--panel); border-bottom:1px solid var(--line); display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap; }
  h1 { margin:0; font-size:18px; letter-spacing:0.6px; }
  .sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .badge { font-family:Consolas,monospace; font-size:12px; padding:6px 10px; border-radius:6px; background:var(--panel2); border:1px solid var(--line); color:var(--cyan); }
  .main { flex:1; display:grid; grid-template-columns:1fr 380px; gap:12px; padding:12px; min-height:0; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; display:flex; flex-direction:column; min-height:0; }
  .card-title { padding:10px 14px; font-size:12px; font-weight:700; color:var(--muted); letter-spacing:0.7px; border-bottom:1px solid var(--line); text-transform:uppercase; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; padding:10px 14px; border-bottom:1px solid var(--line); background:#0d1728; }
  .chip { background:var(--panel2); color:var(--text); border:1px solid var(--line); border-radius:999px; padding:5px 11px; font-size:12px; cursor:pointer; }
  .chip:hover { border-color:var(--cyan); color:var(--cyan); }
  #messages { flex:1; overflow-y:auto; padding:14px; display:flex; flex-direction:column; gap:10px; }
  .msg { max-width:86%; padding:10px 13px; border-radius:10px; white-space:pre-wrap; font-size:13.5px; line-height:1.45; }
  .msg.user { align-self:flex-end; background:#1b3854; border:1px solid #2e5d88; }
  .msg.bot { align-self:flex-start; background:var(--panel2); border:1px solid var(--line); font-family:Consolas,'Segoe UI',monospace; font-size:12.5px; }
  .composer { display:flex; gap:8px; padding:12px; border-top:1px solid var(--line); }
  input[type=text] { flex:1; background:#07101b; color:var(--text); border:1px solid var(--line); border-radius:8px; padding:10px 12px; font-size:14px; outline:none; }
  input[type=text]:focus { border-color:var(--cyan); }
  button.send { background:var(--cyan); color:#05101d; border:none; border-radius:8px; padding:0 18px; font-weight:700; cursor:pointer; }
  .side-body { padding:12px; overflow-y:auto; display:flex; flex-direction:column; gap:12px; font-size:12.5px; }
  .kv { background:var(--panel2); border:1px solid var(--line); border-radius:8px; padding:10px; font-family:Consolas,monospace; line-height:1.5; white-space:pre-wrap; }
  .job { background:#0b1525; border:1px solid var(--line); border-radius:6px; padding:8px; margin-bottom:6px; font-family:Consolas,monospace; font-size:11.5px; }
  @media (max-width:980px) { .main { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>FRUITFLYAI — OFFLINE TASK CHATBOT</h1>
    <div class="sub">Direct local agent: MuJoCo FlyBody + FlyBrainBio (165k neurons) + Live TCP Bridge + Unity 3D</div>
  </div>
  <div id="liveBadge" class="badge">Bridge: probing...</div>
</header>
<div class="main">
  <section class="card">
    <div class="chips" id="chips"></div>
    <div id="messages"></div>
    <form class="composer" id="chatForm">
      <input id="chatInput" type="text" placeholder="Type a task: 'start bridge in position mode', 'drive DNa01+DNa02', 'run sign check', 'show results'..." autocomplete="off" />
      <button class="send" type="submit">Run Task</button>
    </form>
  </section>
  <aside class="card">
    <div class="card-title">Live Telemetry, Learning Rate &amp; Jobs</div>
    <div class="side-body">
      <div class="kv" id="rlBox">Live RL: idle (say 'train brain fly' to watch live LR).<svg id="rlSvg" viewBox="0 0 340 76" style="width:100%;height:76px;display:block;margin-top:6px;background:#09111f;border-radius:6px;border:1px solid #27405e"></svg></div>
      <div class="kv" id="telemBox">Bridge offline.</div>
      <div id="jobsBox">No jobs started yet.</div>
    </div>
  </aside>
</div>
<script>
const QUICK = [
  ["Help", "help"],
  ["Auto Bee Walk", "start autonomous walk"],
  ["Auto Bee Fly", "start autonomous flight"],
  ["Train Bee Fly", "train brain fly"],
  ["Live LR", "live lr"],
  ["RL Results", "show rl results"],
  ["Start Flying!", "start flying"],
  ["Show Results", "show results"],
  ["Start Bridge (Force)", "start bridge in force mode"],
  ["Start Bridge (Position)", "start bridge in position mode"],
  ["Drive DNa01+DNa02", "drive DNa01+DNa02"],
  ["Pause / Resume", "pause"],
  ["Telemetry Status", "telemetry status"],
  ["Stop Bridge", "stop bridge"],
  ["Run Sign Check", "run verify coupling signs"],
  ["Run Pytest (FastBrain)", "run fast brain tests"],
  ["Job Status", "job status"],
  ["Unity Status", "unity status"]
];
const chipsEl = document.getElementById("chips");
const msgsEl = document.getElementById("messages");
const inputEl = document.getElementById("chatInput");
QUICK.forEach(([lbl, cmd]) => {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip";
  b.textContent = lbl;
  b.onclick = () => sendChat(cmd);
  chipsEl.appendChild(b);
});
function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}
function addMsg(role, text) {
  const d = document.createElement("div");
  d.className = "msg " + role;
  d.textContent = text;
  msgsEl.appendChild(d);
  msgsEl.scrollTop = msgsEl.scrollHeight;
}
function renderState(st) {
  if (!st) return;
  const br = st.bridge || {};
  const fr = br.frame;
  const badge = document.getElementById("liveBadge");
  if (br.running && fr) {
    badge.textContent = `LIVE ${fr.mode} | t=${fr.t}s | h=${fr.height_cm}cm | spk=${Math.round(fr.spikes_per_sec||0)}/s`;
  } else if (br.running) {
    badge.textContent = `BRIDGE STARTING (${br.mode} / ${br.driver})`;
  } else {
    badge.textContent = `BRIDGE OFFLINE (127.0.0.1:${br.port})`;
  }
  const tb = document.getElementById("telemBox");
  if (fr) {
    tb.textContent = `Mode: ${fr.mode}\\nDriver: ${fr.driver} | Proprio: ${fr.proprio} | Flowers: ${fr.flowers_collected||0}\\nHeight: ${fr.height_cm} cm | Fwd: ${fr.forward_cm_s} cm/s\\nSpikes: ${fr.spikes_per_sec}/s | VNC: ${(fr.vnc_active_frac*100).toFixed(1)}%\\nDNg100=${fr.DNg100_hz} DNa01=${fr.DNa01_hz} DNa02=${fr.DNa02_hz} MDN=${fr.MDN_hz}`;
  } else {
    tb.textContent = `Bridge: ${br.running ? 'waiting first frame' : 'offline'}\\nNext config: mode=${br.mode}, driver=${br.driver}, proprio=${br.proprio}`;
  }
  const rl = st.rl_live;
  const rb = document.getElementById("rlBox");
  if (rb) {
    let svgEl = document.getElementById("rlSvg");
    if (rl) {
      const status = rl.running ? "TRAINING LIVE" : "LAST RUN";
      const txt = `[${status}] task=${rl.task} | iter ${rl.iter}/${rl.total_iters}\\nLIVE LR: ${rl.lr}  |  sigma: ${rl.sigma_scale}\\nReturn: ${rl.eval_ret} (Best ${rl.best_ret}) | ${rl.eval_s}s | Fl: ${rl.flowers}`;
      if (rb.firstChild && rb.firstChild.nodeType === 3) rb.firstChild.nodeValue = txt;
      else rb.insertBefore(document.createTextNode(txt), rb.firstChild);
      const hist = rl.history || [];
      if (svgEl && hist.length >= 2) {
        const rets = hist.map(h => h.eval_ret);
        const lrs = hist.map(h => h.lr);
        const rMin = Math.min(...rets), rMax = Math.max(...rets, rMin + 1);
        const lMax = Math.max(...lrs, 0.001);
        const ptsR = hist.map((h, i) => `${(10 + (i / (hist.length - 1)) * 320).toFixed(1)},${(66 - ((h.eval_ret - rMin) / (rMax - rMin)) * 54).toFixed(1)}`).join(" ");
        const ptsL = hist.map((h, i) => `${(10 + (i / (hist.length - 1)) * 320).toFixed(1)},${(66 - (h.lr / lMax) * 54).toFixed(1)}`).join(" ");
        svgEl.innerHTML = `<polyline fill="none" stroke="#65d9f2" stroke-width="2" points="${ptsR}"/><polyline fill="none" stroke="#f5c46b" stroke-width="1.5" stroke-dasharray="4 2" points="${ptsL}"/><text x="8" y="12" fill="#65d9f2" font-size="10">Ret</text><text x="34" y="12" fill="#f5c46b" font-size="10">LR</text>`;
      }
    }
  }
  const jb = document.getElementById("jobsBox");
  const jobs = st.jobs || [];
  if (!jobs.length) {
    jb.textContent = "No background jobs yet.";
  } else {
    jb.innerHTML = jobs.slice(-6).reverse().map(j =>
      `<div class="job"><b>#${j.job_id} [${esc(j.status)}]</b> ${esc(j.label)} (${j.elapsed_s}s)<br>${(j.tail||[]).slice(-3).map(esc).join("<br>")}</div>`
    ).join("");
  }
}
async function sendChat(text) {
  if (!text.trim()) return;
  addMsg("user", text);
  try {
    const res = await fetch("/api/chat", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({message: text})
    });
    const data = await res.json();
    addMsg("bot", data.reply || JSON.stringify(data));
    renderState(data.state);
  } catch (e) {
    addMsg("bot", "Request failed: " + e);
  }
}
document.getElementById("chatForm").onsubmit = (e) => {
  e.preventDefault();
  const txt = inputEl.value;
  inputEl.value = "";
  sendChat(txt);
};
async function pollState() {
  try {
    const res = await fetch("/api/state");
    renderState(await res.json());
  } catch (e) {}
}
addMsg("bot", "FruitFlyAI Offline Chatbot ready. Click a quick task chip or type an instruction (e.g. 'help').");
pollState();
setInterval(pollState, 1200);
</script>
</body>
</html>
"""


def create_web_server(
    chatbot: FruitFlyChatbot,
    host: str = "127.0.0.1",
    port: int = 8768,
) -> ThreadingHTTPServer:
    """Create local HTTP server exposing GET /, /api/health, /api/state, and POST /api/chat."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = _WEB_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "offline": True})
            elif path == "/api/state":
                self._send_json(HTTPStatus.OK, chatbot.full_state())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            if path != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid json"})
                return
            msg = str(data.get("message", "")).strip()
            if not msg:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty message"})
                return
            result = chatbot.handle(msg)
            self._send_json(HTTPStatus.OK, result)

    return ThreadingHTTPServer((host, int(port)), Handler)


def run_web_server(host: str = "127.0.0.1", port: int = 8768, open_browser: bool = True) -> None:
    bot = FruitFlyChatbot()
    srv = create_web_server(bot, host=host, port=port)
    url = f"http://{host}:{srv.server_port}"
    print(f"FruitFlyAI Offline Chatbot Web UI listening at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        bot.close()


def run_repl(bot: FruitFlyChatbot) -> int:
    print("FruitFlyAI Offline Task Chatbot (type 'help' or 'exit').", flush=True)
    try:
        while True:
            try:
                line = input("fly> ")
            except EOFError:
                break
            if line.strip().lower() in ("quit", "exit", ":q"):
                break
            if not line.strip():
                continue
            res = bot.handle(line)
            print(res["reply"], flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        bot.close()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FruitFlyAI Offline Deterministic Task Chatbot")
    ap.add_argument("--web", action="store_true", help="Serve interactive Web Chat UI (127.0.0.1:8768)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--ask", type=str, default=None, help="Execute one instruction and print the response")
    ap.add_argument("--json", action="store_true", help="Emit JSON output with --ask")
    args = ap.parse_args(argv)

    if args.web:
        run_web_server(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    bot = FruitFlyChatbot()
    if args.ask is not None:
        try:
            res = bot.handle(args.ask)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(res["reply"])
            return 0 if res["ok"] else 1
        finally:
            bot.close()

    return run_repl(bot)


if __name__ == "__main__":
    raise SystemExit(main())
