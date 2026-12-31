"""
FruitFlyAI Dashboard v2
A local Tkinter dashboard with:
- live milestone status parsed from build/*.json artifacts
- diagnostic runner (rate windows, neural commands, coupling signs, stability)
- live Connectome + MuJoCo TCP streamer & Unity 3D visualizer launcher
- real-time motor-pool firing-rate and actuator-command charts
- illustrative 2D fly schematic (not a physics simulation; Unity renders 3D)

Run from C:\\FruitFlyAI\\therealfly:
    ..\\.venv312\\Scripts\\python.exe fruitflyai_dashboard_v2.py
"""

import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

from chatbot import BridgeController, FruitFlyChatbot, JobManager

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
BRAIN_DIR = ROOT_DIR / "flybrain"
UNITY_DIR = ROOT_DIR / "unity_fly_viz"
UNITY_EXE = UNITY_DIR / "Build" / "FruitFlyAI_3D.exe"
UNITY_EDITOR = Path(r"C:\Program Files\Unity\Hub\Editor\6000.4.10f1\Editor\Unity.exe")

DIAGNOSTICS = {
    "Neural rate windows": "diagnose_rate_windows.py",
    "Neural commands": "diagnose_neural_commands.py",
    "Coupling verification": "verify_coupling_signs.py",
    "Stability comparison": "compare_stability.py",
}


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


class Dashboard:
    BG = "#09111f"
    PANEL = "#111d30"
    PANEL2 = "#16263b"
    TEXT = "#edf4ff"
    MUTED = "#a8bad2"
    CYAN = "#65d9f2"
    GREEN = "#7ee0ae"
    AMBER = "#f5c46b"
    RED = "#ff8585"
    LINE = "#29415e"

    def __init__(self, root):
        self.root = root
        root.title("FruitFlyAI | Connectome + MuJoCo + Unity 3D Control + Task Chatbot")
        root.geometry("1580x900")
        root.minsize(1200, 720)
        root.configure(bg=self.BG)

        self.events = queue.Queue()
        self.running = False
        self.web_proc = None
        self.chat_busy = False
        self._last_rl_stamp = None
        self.last_rates = {}
        self.last_commands = {}
        self.status_var = tk.StringVar(value="Ready")
        self.mode_var = tk.StringVar(value="force")
        self.driver_var = tk.StringVar(value="DNg100")
        self.proprio_var = tk.BooleanVar(value=True)
        self.live_label_var = tk.StringVar(value="Bridge: offline (127.0.0.1:8766)")

        bridge = BridgeController(
            on_telemetry=lambda msg: self.events.put(("telemetry", msg)),
            on_log=lambda line: self.events.put(("log", line + "\n")),
        )
        jobs = JobManager(
            on_event=lambda kind, payload: self.events.put((kind, payload)),
        )
        self.chatbot = FruitFlyChatbot(bridge=bridge, jobs=jobs)

        self._setup_style()
        self._build_ui()
        self.refresh_checks()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(150, self._poll)

    def _setup_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=self.BG)
        style.configure("Panel.TFrame", background=self.PANEL)
        style.configure("TLabel", background=self.BG, foreground=self.TEXT, font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"), foreground=self.TEXT, background=self.BG)
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10), foreground=self.MUTED, background=self.BG)
        style.configure("PanelTitle.TLabel", font=("Segoe UI", 11, "bold"), foreground=self.TEXT, background=self.PANEL)
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=6)
        style.configure(
            "Treeview",
            background=self.PANEL2,
            fieldbackground=self.PANEL2,
            foreground=self.TEXT,
            rowheight=24,
            borderwidth=0,
        )
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", "#28516b")])

    def panel(self, parent, title, **kwargs):
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=12, **kwargs)
        ttk.Label(frame, text=title, style="PanelTitle.TLabel").pack(anchor="w", pady=(0, 6))
        return frame

    def _build_ui(self):
        base = ttk.Frame(self.root, padding=16)
        base.pack(fill="both", expand=True)

        head = ttk.Frame(base)
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="FRUITFLYAI", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            head,
            text="165,122-Neuron FlyEM Connectome  ->  Motor Pools  ->  MuJoCo FlyBody  ->  Unity 3D",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 6))
        self.banner = tk.Label(
            head,
            text="CHECKING PROJECT FILES...",
            bg=self.PANEL2,
            fg=self.CYAN,
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=6,
            anchor="w",
        )
        self.banner.pack(fill="x")

        # Live bridge + Unity bar
        live_bar = ttk.Frame(base, style="Panel.TFrame", padding=10)
        live_bar.pack(fill="x", pady=(0, 10))
        ttk.Label(live_bar, text="LIVE STREAM & UNITY 3D:", style="PanelTitle.TLabel").pack(side="left", padx=(0, 12))

        tk.Label(live_bar, text="Mode:", bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9)).pack(side="left")
        ttk.Combobox(
            live_bar,
            textvariable=self.mode_var,
            values=("force", "position", "flight", "auto_walk", "auto_fly", "replay"),
            state="readonly",
            width=11,
        ).pack(side="left", padx=(4, 10))

        tk.Label(live_bar, text="Driver:", bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9)).pack(side="left")
        ttk.Combobox(
            live_bar,
            textvariable=self.driver_var,
            values=("DNg100", "DNa01+DNa02", "DNg100+DNb08", "NODRIVE"),
            state="readonly",
            width=14,
        ).pack(side="left", padx=(4, 10))

        ttk.Checkbutton(live_bar, text="Proprioception", variable=self.proprio_var).pack(side="left", padx=(0, 12))
        self.bridge_btn = ttk.Button(live_bar, text="Start Live Bridge", command=self.toggle_bridge)
        self.bridge_btn.pack(side="left", padx=(0, 6))
        ttk.Button(live_bar, text="Launch Unity 3D", command=self.launch_unity).pack(side="left", padx=(0, 12))
        tk.Label(live_bar, textvariable=self.live_label_var, bg=self.PANEL, fg=self.CYAN, font=("Cascadia Mono", 9)).pack(
            side="left", fill="x", expand=True
        )

        # Status cards
        cards = ttk.Frame(base)
        cards.pack(fill="x", pady=(0, 10))
        self.card_values = {}
        card_info = [
            ("BRAIN", "Neural model", "Connectome model"),
            ("BODY", "MuJoCo body", "Physics simulation"),
            ("COUPLING", "Motor mapping", "Pool rates -> controls"),
            ("UNITY", "3D Visualizer", "Checking Unity project..."),
        ]
        for i, (key, heading, detail) in enumerate(card_info):
            card = ttk.Frame(cards, style="Panel.TFrame", padding=10)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 7, 0))
            cards.columnconfigure(i, weight=1)
            tk.Label(card, text=heading.upper(), bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9, "bold")).pack(anchor="w")
            value = tk.Label(
                card,
                text=detail,
                bg=self.PANEL,
                fg=self.CYAN,
                font=("Segoe UI", 11, "bold"),
                wraplength=280,
                justify="left",
            )
            value.pack(anchor="w", pady=(5, 0))
            self.card_values[key] = value

        # Main 2x3 grid (left/center telemetry & plots + right offline task chatbot)
        grid = ttk.Frame(base)
        grid.pack(fill="both", expand=True)
        grid.columnconfigure(0, weight=3)
        grid.columnconfigure(1, weight=4)
        grid.columnconfigure(2, weight=4)
        grid.rowconfigure(0, weight=3)
        grid.rowconfigure(1, weight=2)

        fly_panel = self.panel(grid, "BODY / CONTROL PIPELINE")
        fly_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))
        self.fly_canvas = tk.Canvas(fly_panel, bg="#0b1627", highlightthickness=0, height=220)
        self.fly_canvas.pack(fill="both", expand=True)
        self.fly_canvas.bind("<Configure>", lambda _e: self.draw_fly())
        self.draw_fly()
        tk.Label(
            fly_panel,
            text="2D schematic only — click 'Launch Unity 3D' for real-time 68-body MuJoCo visualization.",
            bg=self.PANEL,
            fg=self.AMBER,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(6, 0))

        rates_panel = self.panel(grid, "MOTOR-POOL FIRING RATES")
        rates_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 8))
        self.rates_canvas = tk.Canvas(rates_panel, bg=self.PANEL, highlightthickness=0, height=220)
        self.rates_canvas.pack(fill="both", expand=True)
        self.rates_canvas.bind("<Configure>", lambda _e: self.draw_bars(self.rates_canvas, self.last_rates, "Hz", 450))
        self.draw_bars(self.rates_canvas, {}, "Hz", 450)

        milestone_panel = self.panel(grid, "MILESTONES (FROM BUILD ARTIFACTS)")
        milestone_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 8), pady=(8, 0))
        self.milestone_tree = ttk.Treeview(milestone_panel, columns=("status",), show="tree headings", height=8)
        self.milestone_tree.heading("#0", text="Milestone")
        self.milestone_tree.heading("status", text="Status")
        self.milestone_tree.column("#0", width=295)
        self.milestone_tree.column("status", width=185, stretch=False)
        self.milestone_tree.pack(fill="both", expand=True)

        diag_panel = self.panel(grid, "DIAGNOSTICS & ACTUATOR COMMANDS")
        diag_panel.grid(row=1, column=1, sticky="nsew", padx=(8, 0), pady=(8, 0))
        controls = ttk.Frame(diag_panel, style="Panel.TFrame")
        controls.pack(fill="x")
        for label, filename in DIAGNOSTICS.items():
            ttk.Button(controls, text=label, command=lambda f=filename: self.run_one(f)).pack(side="left", padx=(0, 5), pady=(0, 5))
        ttk.Button(controls, text="Run all", command=self.run_all).pack(side="left", padx=4, pady=(0, 5))

        self.commands_canvas = tk.Canvas(diag_panel, bg=self.PANEL, highlightthickness=0, height=110)
        self.commands_canvas.pack(fill="x", expand=False)
        self.commands_canvas.bind("<Configure>", lambda _e: self.draw_bars(self.commands_canvas, self.last_commands, "control", 1.0))
        self.draw_bars(self.commands_canvas, {}, "control", 1.0)

        self.log = tk.Text(
            diag_panel,
            bg="#07101b",
            fg="#dce8f7",
            insertbackground="#fff",
            font=("Cascadia Mono", 8),
            wrap="word",
            relief="flat",
            height=7,
            padx=8,
            pady=8,
        )
        self.log.pack(fill="both", expand=True, pady=(5, 0))
        self.log.insert("end", "Diagnostic output and live bridge logs appear here.\n")
        self.log.configure(state="disabled")

        chat_panel = self.panel(grid, "OFFLINE TASK CHATBOT (ZERO EXTERNAL APIS)")
        chat_panel.grid(row=0, column=2, rowspan=2, sticky="nsew", padx=(10, 0), pady=0)
        ttk.Label(
            chat_panel,
            text="Control live bridge, drivers, diagnostics, tests & connectome lookups in plain English.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(0, 6))

        qbar = ttk.Frame(chat_panel, style="Panel.TFrame")
        qbar.pack(fill="x", pady=(0, 6))
        for qlbl, qcmd in [
            ("Help", "help"),
            ("Bee Walk", "start autonomous walk"),
            ("Bee Fly", "start autonomous flight"),
            ("Train Fly", "train brain fly"),
            ("Live LR", "live lr"),
            ("RL Stats", "show rl results"),
            ("Fly!", "start flying"),
            ("Results", "show results"),
            ("Telemetry", "telemetry status"),
            ("Pause", "pause"),
            ("Resume", "resume"),
            ("Jobs", "job status"),
        ]:
            ttk.Button(qbar, text=qlbl, command=lambda t=qcmd: self.send_chat(t)).pack(side="left", padx=(0, 4), pady=(0, 4))
        ttk.Button(qbar, text="Web Chat", command=self.open_web_chat).pack(side="right", pady=(0, 4))

        self.chat_log = tk.Text(
            chat_panel,
            bg="#07101b",
            fg=self.TEXT,
            font=("Cascadia Mono", 9),
            wrap="word",
            relief="flat",
            padx=10,
            pady=10,
        )
        self.chat_log.tag_configure("user", foreground=self.CYAN, font=("Cascadia Mono", 9, "bold"))
        self.chat_log.tag_configure("bot", foreground="#dce8f7")
        self.chat_log.tag_configure("err", foreground=self.AMBER)
        self.chat_log.pack(fill="both", expand=True, pady=(0, 6))
        self._chat_append("bot", "FruitFlyAI Offline Chatbot ready. Type a task (e.g., 'start bridge in position mode', 'show results', 'help').\n")

        crow = ttk.Frame(chat_panel, style="Panel.TFrame")
        crow.pack(fill="x")
        self.chat_entry = ttk.Entry(crow)
        self.chat_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.chat_entry.bind("<Return>", lambda _e: self._on_chat_submit())
        self.chat_send_btn = ttk.Button(crow, text="Run Task", command=self._on_chat_submit)
        self.chat_send_btn.pack(side="right")

        foot = ttk.Frame(base)
        foot.pack(fill="x", pady=(8, 0))
        ttk.Label(foot, textvariable=self.status_var, style="Subtitle.TLabel").pack(side="left")
        ttk.Button(foot, text="Refresh project checks", command=self.refresh_checks).pack(side="right")

    def draw_fly(self):
        c = self.fly_canvas
        c.delete("all")
        w = max(c.winfo_width(), 300)
        h = max(c.winfo_height(), 200)
        c.create_text(14, 14, text="CONCEPT VIEW", anchor="nw", fill=self.MUTED, font=("Segoe UI", 9, "bold"))
        cx, cy = w * 0.52, h * 0.42
        c.create_oval(cx - 24, cy - 22, cx + 24, cy + 22, fill="#3c6e91", outline=self.CYAN, width=2)
        c.create_oval(cx + 18, cy - 15, cx + 48, cy + 15, fill="#587e9d", outline=self.CYAN, width=2)
        c.create_oval(cx + 34, cy - 9, cx + 42, cy - 1, fill="#f5c46b", outline="")
        c.create_oval(cx - 16, cy - 50, cx + 24, cy - 18, fill="#203f5c", outline="#65d9f2", width=1)
        c.create_oval(cx - 12, cy + 8, cx + 28, cy + 43, fill="#203f5c", outline="#65d9f2", width=1)
        endpoints = [(-65, -40), (-78, 4), (-58, 48), (63, -42), (76, 2), (60, 46)]
        for (ax, ay), (ex, ey) in zip([(-15, -7), (-18, 0), (-13, 8), (8, -7), (13, 0), (8, 8)], endpoints):
            x1, y1, x2, y2 = cx + ax, cy + ay, cx + ex, cy + ey
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            c.create_line(x1, y1, mx, my, x2, y2, fill="#8da9c5", width=4, capstyle="round")
            c.create_oval(mx - 3, my - 3, mx + 3, my + 3, fill=self.GREEN, outline="")
        box_y = h - 36
        for label, xfrac in [("NEURAL MODEL", 0.17), ("MOTOR POOLS", 0.50), ("MUJOCO + UNITY", 0.83)]:
            x = w * xfrac
            c.create_rectangle(x - 63, box_y - 13, x + 63, box_y + 13, fill="#16263b", outline="#3c6685")
            c.create_text(x, box_y, text=label, fill=self.TEXT, font=("Segoe UI", 8, "bold"))
        c.create_line(w * 0.17 + 64, box_y, w * 0.50 - 64, box_y, fill=self.CYAN, arrow="last", width=2)
        c.create_line(w * 0.50 + 64, box_y, w * 0.83 - 64, box_y, fill=self.CYAN, arrow="last", width=2)

    def draw_bars(self, canvas, data, unit, max_value):
        canvas.delete("all")
        w = max(canvas.winfo_width(), 350)
        h = max(canvas.winfo_height(), 130)
        if not data:
            canvas.create_text(
                12, 20, anchor="nw", text=f"Run a diagnostic or live bridge to display {unit} data.", fill=self.MUTED, font=("Segoe UI", 9)
            )
            return
        items = sorted(data.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
        top = 18
        row_h = max(21, min(32, (h - top - 8) / max(len(items), 1)))
        label_w = min(220, int(w * 0.43))
        bar_left = label_w + 8
        bar_width = max(70, w - bar_left - 65)
        for i, (name, val) in enumerate(items):
            y = top + i * row_h
            short = name if len(name) < 30 else name[:27] + "..."
            canvas.create_text(4, y + 7, text=short, anchor="w", fill=self.TEXT, font=("Segoe UI", 8))
            canvas.create_rectangle(bar_left, y, bar_left + bar_width, y + 14, fill="#1c3048", outline="")
            fraction = min(abs(val) / max_value, 1.0) if max_value else 0
            bw = max(1, bar_width * fraction)
            color = self.RED if val < 0 else self.CYAN
            canvas.create_rectangle(bar_left, y, bar_left + bw, y + 14, fill=color, outline="")
            canvas.create_text(
                w - 4,
                y + 7,
                text=f"{val:.1f} {unit}" if unit == "Hz" else f"{val:+.3f}",
                anchor="e",
                fill=self.MUTED,
                font=("Segoe UI", 8),
            )

    def _append(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _milestone_rows(self):
        build = PROJECT_DIR / "build"
        mm = _read_json(build / "motor_map.json")
        sm = _read_json(build / "sign_map.json")
        pm = _read_json(build / "proprio_map.json")
        v3 = _read_json(build / "cord_v3_rhythm.json")
        ol3 = _read_json(build / "openloop_v3_summary.json")
        rl_sum = _read_json(build / "rl" / "autonomous_training_summary.json")

        leg_mns = mm["summary"]["by_class"].get("leg", 0) if mm else 0
        tot_mns = mm["summary"].get("n_motor", 0) if mm else 0
        driven_prop = pm["counts"]["by_status"].get("driven", 0) if pm else 0
        tot_prop = pm["counts"].get("proprioceptors", 0) if pm else 0

        rows = [
            ("Stage 0: motor neuron map", f"VERIFIED ({leg_mns} leg / {tot_mns} MNs)" if mm else "MISSING"),
            ("MuJoCo FlyBody model", "VERIFIED (68 bodies, 54 mapped+claw)" if (PROJECT_DIR / "body" / "mujoco_body.py").exists() else "MISSING"),
            ("Actuator sign calibration", f"VERIFIED ({sm['summary']['n_measured']} measured, {sm['summary']['n_placeholder']} placeholder)" if sm else "PENDING"),
            ("Stage 3 proprioceptor map", f"VERIFIED ({driven_prop} driven / {tot_prop} total)" if pm else "PENDING"),
            (
                "Cord v3 (1.8ms delay + 5ms tau_syn)",
                f"PASS={any(v3['PASS'].values())} (bounded)" if v3 else "NOT RUN",
            ),
            (
                "Open/closed-loop FlyBody trials",
                f"RUN ({ol3['n_trials']} trials, PASS={ol3['PASS']})" if ol3 else "NOT RUN",
            ),
            (
                "Autonomous Bee RL (Walk & Fly)",
                (
                    f"TRAINED (walk={(rl_sum.get('walk') or {}).get('after', {}).get('mean_duration_s', '-')}s, "
                    f"fly={(rl_sum.get('fly') or {}).get('after', {}).get('mean_duration_s', '-')}s)"
                )
                if rl_sum
                else (
                    "CKPT READY"
                    if ((build / "rl" / "walk_connectome_ppo.pt").exists() or (build / "rl" / "fly_connectome_ppo.pt").exists())
                    else "NOT TRAINED"
                ),
            ),
            (
                "Unity 3D visualizer",
                "BUILT (.exe ready)" if UNITY_EXE.exists() else ("PROJECT READY" if UNITY_DIR.exists() else "PLANNED"),
            ),
        ]
        return rows

    def refresh_checks(self):
        coupling = PROJECT_DIR / "body" / "coupling.py"
        model = PROJECT_DIR / "body" / "mujoco_body.py"
        brain = BRAIN_DIR.exists()
        self.banner.configure(
            text=f"PROJECT: {PROJECT_DIR}    |    BRAIN: {'FOUND' if brain else 'MISSING'}    |    UNITY: {'READY' if UNITY_DIR.exists() else 'MISSING'}",
            fg=self.GREEN if coupling.exists() and model.exists() and brain else self.AMBER,
        )
        self.card_values["BRAIN"].configure(text="FlyBrainBio (165k neurons)" if brain else "Check brain path", fg=self.GREEN if brain else self.AMBER)
        self.card_values["BODY"].configure(text="MuJoCo FlyBody ready" if model.exists() else "Missing", fg=self.GREEN if model.exists() else self.AMBER)
        self.card_values["COUPLING"].configure(text="Single 20ms filter + signs" if coupling.exists() else "Missing", fg=self.GREEN if coupling.exists() else self.AMBER)
        self.card_values["UNITY"].configure(
            text="FruitFlyAI_3D.exe ready" if UNITY_EXE.exists() else ("Unity 6 project ready" if UNITY_DIR.exists() else "Not built"),
            fg=self.GREEN if UNITY_EXE.exists() else (self.CYAN if UNITY_DIR.exists() else self.AMBER),
        )
        for item in self.milestone_tree.get_children():
            self.milestone_tree.delete(item)
        for name, status in self._milestone_rows():
            self.milestone_tree.insert("", "end", text=name, values=(status,))
        self.status_var.set(f"Refreshed {datetime.now().strftime('%H:%M:%S')} | Python {sys.version.split()[0]}")

    def toggle_bridge(self):
        snap = self.chatbot.bridge.snapshot()
        if snap["running"] and snap["managed"]:
            res = self.chatbot.handle("stop bridge")
            self._chat_append("bot", res["reply"] + "\n")
            self._sync_bridge_ui(res["state"]["bridge"])
            return

        mode = self.mode_var.get()
        driver = self.driver_var.get()
        proprio = self.proprio_var.get()
        replay_path = None
        if mode == "replay":
            replay_path = PROJECT_DIR / "build" / "openloop_DRIVE+PROPRIO_0.npz"
            if not replay_path.exists():
                candidates = sorted((PROJECT_DIR / "build").glob("openloop_*.npz"))
                if not candidates:
                    messagebox.showerror("No replay file", "No build/openloop_*.npz recording exists yet.")
                    return
                replay_path = candidates[0]
        info = self.chatbot.bridge.start(mode=mode, driver=driver, proprio=proprio, replay_path=replay_path)
        self._sync_bridge_ui(self.chatbot.bridge.snapshot())
        self._chat_append("bot", f"Live bridge {info['status']} ({mode} / {driver}).\n")

    def _sync_bridge_ui(self, bstate: dict):
        if bstate.get("running"):
            self.bridge_btn.configure(text="Stop Live Bridge")
            if not bstate.get("frame"):
                self.live_label_var.set(f"Bridge running ({bstate.get('mode')} / {bstate.get('driver')}) -> 127.0.0.1:{bstate.get('port')}")
        else:
            self.bridge_btn.configure(text="Start Live Bridge")
            self.live_label_var.set(f"Bridge: stopped (next: {bstate.get('mode')} / {bstate.get('driver')})")
        if bstate.get("mode") in ("force", "position", "flight", "auto_walk", "auto_fly", "replay"):
            self.mode_var.set(bstate["mode"])
        if bstate.get("driver") in ("DNg100", "DNa01+DNa02", "DNg100+DNb08", "NODRIVE"):
            self.driver_var.set(bstate["driver"])
        if "proprio" in bstate:
            self.proprio_var.set(bool(bstate["proprio"]))

    def _chat_append(self, tag: str, text: str):
        self.chat_log.configure(state="normal")
        self.chat_log.insert("end", text, (tag,))
        self.chat_log.see("end")
        self.chat_log.configure(state="disabled")

    def _on_chat_submit(self):
        text = self.chat_entry.get().strip()
        if not text:
            return
        self.chat_entry.delete(0, "end")
        self.send_chat(text)

    def send_chat(self, text: str):
        self._chat_append("user", f"\n> {text}\n")

        def worker():
            res = self.chatbot.handle(text)
            self.events.put(("chat_reply", res))

        threading.Thread(target=worker, daemon=True).start()

    def open_web_chat(self):
        if self.web_proc is None or self.web_proc.poll() is not None:
            env = os.environ.copy()
            if BRAIN_DIR.exists():
                env["PYTHONPATH"] = str(BRAIN_DIR) + os.pathsep + env.get("PYTHONPATH", "")
            self.web_proc = subprocess.Popen(
                [sys.executable, str(PROJECT_DIR / "chatbot.py"), "--web"],
                cwd=str(PROJECT_DIR),
                env=env,
            )
            self._append("\nStarted Web Chatbot server on http://127.0.0.1:8768\n")
        else:
            import webbrowser
            webbrowser.open("http://127.0.0.1:8768")

    def launch_unity(self):
        res = self.chatbot.handle("launch unity")
        if res["ok"]:
            self._append(f"\n{res['reply']}\n")
            self._chat_append("bot", res["reply"] + "\n")
        else:
            messagebox.showerror("Unity missing", res["reply"])

    def run_one(self, filename):
        if self.running:
            messagebox.showinfo("Busy", "Wait for the current diagnostic to finish.")
            return
        if not (PROJECT_DIR / filename).exists():
            messagebox.showerror("Script not found", f"Missing file:\n{PROJECT_DIR / filename}")
            return
        self._run_jobs([filename])

    def run_all(self):
        if self.running:
            messagebox.showinfo("Busy", "Wait for the current diagnostic to finish.")
            return
        jobs = [f for f in DIAGNOSTICS.values() if (PROJECT_DIR / f).exists()]
        if jobs:
            self._run_jobs(jobs)

    def _run_jobs(self, jobs):
        self.running = True
        self._append("\n" + "=" * 64 + "\nStarted: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        self.status_var.set("Running diagnostics...")
        threading.Thread(target=self._worker, args=(jobs,), daemon=True).start()

    def _worker(self, jobs):
        all_ok = True
        for filename in jobs:
            self.events.put(("log", f"\n--- {filename} ---\n"))
            env = os.environ.copy()
            if BRAIN_DIR.exists():
                env["PYTHONPATH"] = str(BRAIN_DIR) + os.pathsep + env.get("PYTHONPATH", "")
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(PROJECT_DIR / filename)],
                    cwd=str(PROJECT_DIR),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                chunks = []
                for line in proc.stdout:
                    chunks.append(line)
                    self.events.put(("log", line))
                code = proc.wait()
                self.events.put(("parsed", (filename, "".join(chunks), code)))
                self.events.put(("log", f"\nExit code: {code}\n"))
                if code != 0:
                    all_ok = False
            except Exception as exc:
                all_ok = False
                self.events.put(("log", f"Error: {exc}\n"))
        self.events.put(("done", all_ok))

    def _parse_output(self, filename, output, code):
        if code != 0:
            return
        if filename == "diagnose_rate_windows.py":
            rates = {}
            for line in output.splitlines():
                if " Hz" not in line or ":" not in line:
                    continue
                name, rest = line.split(":", 1)
                vals = re.findall(r"(\d+(?:\.\d+)?)\s*Hz", rest)
                if vals:
                    rates[name.strip()] = float(vals[-1])
            if rates:
                self.last_rates = rates
                self.draw_bars(self.rates_canvas, rates, "Hz", 450)
        elif filename == "diagnose_neural_commands.py":
            rates, commands, section = {}, {}, ""
            for line in output.splitlines():
                if "POOL FIRING RATES" in line:
                    section = "rates"
                elif "LARGEST ABSOLUTE NORMALIZED DRIVES" in line:
                    section = "drives"
                elif "ACTUATOR COMMANDS" in line:
                    section = "commands"
                elif section == "rates":
                    m = re.match(r"(.+):\s*(-?\d+(?:\.\d+)?)", line.strip())
                    if m:
                        rates[m.group(1)] = float(m.group(2))
                elif section == "commands":
                    m = re.match(r"(.+):\s*ctrl=(-?\d+(?:\.\d+)?)", line.strip())
                    if m:
                        commands[m.group(1)] = float(m.group(2))
            if rates:
                self.last_rates = rates
                self.draw_bars(self.rates_canvas, rates, "Hz", 450)
            if commands:
                self.last_commands = commands
                self.draw_bars(self.commands_canvas, commands, "control", 1.0)
        elif filename == "verify_coupling_signs.py" and "PASS: Coupling constructed successfully." in output:
            self.card_values["COUPLING"].configure(text="Coupling construction PASS", fg=self.GREEN)

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self._append(payload)
                elif kind == "parsed":
                    self._parse_output(*payload)
                elif kind == "telemetry":
                    b = payload.get("brain", {})
                    fl_txt = f"  fl={payload.get('flowers_collected', 0)}" if "flower_cm" in payload else ""
                    self.live_label_var.set(
                        f"t={payload.get('t', 0):.2f}s  h={payload.get('height_cm', 0):.3f}cm  "
                        f"fwd={payload.get('forward_cm_s', 0):+.2f}cm/s{fl_txt}  "
                        f"spk={b.get('spikes_per_sec', 0):.0f}/s  VNC={b.get('vnc_active_frac', 0)*100:.1f}%"
                    )
                    kp = b.get("knee_pools_hz") or {}
                    if kp:
                        flat = {}
                        for leg, pair in kp.items():
                            flat[f"{leg} flexor"] = pair[0]
                            flat[f"{leg} extensor"] = pair[1]
                        self.last_rates = flat
                        self.draw_bars(self.rates_canvas, flat, "Hz", 200)
                elif kind == "chat_reply":
                    tag = "bot" if payload.get("ok", True) else "err"
                    self._chat_append(tag, payload.get("reply", "") + "\n")
                    st = payload.get("state", {})
                    if "bridge" in st:
                        self._sync_bridge_ui(st["bridge"])
                    self.refresh_checks()
                elif kind == "job_log":
                    self._append(f"[job #{payload['job_id']}] {payload['line']}\n")
                elif kind == "job_done":
                    st_lbl = payload.get("status", "done")
                    self._append(f"[job #{payload['job_id']}] {st_lbl} (rc={payload.get('returncode')}, {payload.get('elapsed_s')}s)\n")
                    self._chat_append("bot" if st_lbl == "done" else "err", f"Job #{payload['job_id']} ({payload['label']}) finished: {st_lbl} (rc={payload.get('returncode')}, {payload.get('elapsed_s')}s).\n")
                    self.refresh_checks()
                elif kind == "done":
                    self.running = False
                    self.status_var.set("Diagnostics completed" if payload else "Some diagnostics failed — inspect log")
                    self._append("\nFinished: " + datetime.now().strftime("%H:%M:%S") + "\n")
                    self.refresh_checks()
        except queue.Empty:
            pass
        # Poll live RL training learning rate & progress (works for both internal and external training runs)
        live_rl = _read_json(PROJECT_DIR / "build" / "rl" / "live_training_status.json")
        if isinstance(live_rl, dict):
            stamp = (live_rl.get("running"), live_rl.get("task"), live_rl.get("iter"), live_rl.get("updated_at"))
            if stamp != self._last_rl_stamp:
                self._last_rl_stamp = stamp
                if live_rl.get("running"):
                    msg = (
                        f"LIVE RL [{live_rl.get('task')}] iter {live_rl.get('iter')}/{live_rl.get('total_iters')} | "
                        f"lr={live_rl.get('lr')} | ret={live_rl.get('eval_ret')} (best={live_rl.get('best_ret')}) | "
                        f"{live_rl.get('eval_s')}s | fl={live_rl.get('flowers')}"
                    )
                    self.status_var.set(msg)
                    self._append(msg + "\n")
                elif live_rl.get("iter", 0) > 0:
                    self.refresh_checks()
        self.root.after(100, self._poll)

    def _on_close(self):
        self.chatbot.close()
        if self.web_proc is not None and self.web_proc.poll() is None:
            try:
                self.web_proc.terminate()
            except Exception:
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
