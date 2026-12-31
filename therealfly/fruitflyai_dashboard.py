"""
FruitFlyAI Progress Dashboard
-----------------------------
A lightweight Tkinter dashboard for the existing Windows project.

Expected project:
  C:\FruitFlyAI\therealfly
  C:\FruitFlyAI\flybrain

This dashboard does not change the neural model or coupling settings.
It runs existing diagnostic scripts when available and labels unverified
capabilities honestly. Python's standard library + Tkinter are sufficient.
"""

import os
import re
import sys
import queue
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime

PROJECT_DIR = Path(__file__).resolve().parent
BRAIN_DIR = Path(r"C:\FruitFlyAI\flybrain")

DIAGNOSTICS = {
    "Neural rate windows": "diagnose_rate_windows.py",
    "Neural commands": "diagnose_neural_commands.py",
    "Coupling verification": "verify_coupling_signs.py",
    "Stability comparison": "compare_stability.py",
}


class FruitFlyDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("FruitFlyAI | Project Progress")
        self.root.geometry("1180x790")
        self.root.minsize(980, 680)
        self.root.configure(bg="#0b1220")
        self.events = queue.Queue()
        self.running = False
        self.status_vars = {}
        self._style()
        self._build()
        self._refresh_project_checks()
        self.root.after(150, self._poll_events)

    def _style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#0b1220")
        style.configure("Card.TFrame", background="#111c2e")
        style.configure("TLabel", background="#0b1220", foreground="#e5edf8",
                        font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"),
                        foreground="#f3f7ff", background="#0b1220")
        style.configure("Sub.TLabel", font=("Segoe UI", 10),
                        foreground="#a9bad1", background="#0b1220")
        style.configure("CardTitle.TLabel", font=("Segoe UI", 11, "bold"),
                        foreground="#f3f7ff", background="#111c2e")
        style.configure("CardText.TLabel", font=("Segoe UI", 10),
                        foreground="#b9c8dc", background="#111c2e")
        style.configure("Status.TLabel", font=("Segoe UI", 10, "bold"),
                        foreground="#7dd3fc", background="#111c2e")
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=8)
        style.configure("Treeview", background="#111c2e", fieldbackground="#111c2e",
                        foreground="#e5edf8", rowheight=26)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build(self):
        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(header, text="FRUITFLYAI", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Connectome-inspired neural activity  →  motor coupling  →  simulated body",
            style="Sub.TLabel"
        ).pack(anchor="w", pady=(3, 12))

        self.banner = tk.Label(
            header, text="PROJECT CHECKING…", bg="#17283b", fg="#7dd3fc",
            font=("Segoe UI", 10, "bold"), padx=12, pady=7
        )
        self.banner.pack(anchor="w", pady=(0, 12))

        cards = ttk.Frame(outer)
        cards.pack(fill="x", pady=(0, 12))
        card_data = [
            ("NEURAL MODEL", "flysim_fast / connectome", "Loaded when diagnostic succeeds"),
            ("SIMULATED BODY", "MuJoCo / FlyBody", "Body construction tested previously"),
            ("MOTOR COUPLING", "Motor pools → actuators", "44 mapped actuators in recent test"),
            ("STABILITY", "Pose and contact checks", "Stable autonomous walking not yet demonstrated"),
        ]
        for i, (title, headline, detail) in enumerate(card_data):
            card = ttk.Frame(cards, style="Card.TFrame", padding=12)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 7, 0))
            cards.columnconfigure(i, weight=1)
            ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor="w")
            ttk.Label(card, text=headline, style="Status.TLabel").pack(anchor="w", pady=(8, 4))
            ttk.Label(card, text=detail, style="CardText.TLabel",
                      wraplength=215, justify="left").pack(anchor="w")
            self.status_vars[title] = card

        middle = ttk.Frame(outer)
        middle.pack(fill="both", expand=True)

        left = ttk.Frame(middle, style="Card.TFrame", padding=12)
        left.pack(side="left", fill="y", padx=(0, 10))
        ttk.Label(left, text="PROJECT MILESTONES", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 8))
        self.milestones = [
            ("Neural model loads", "VERIFIED"),
            ("MuJoCo body loads", "VERIFIED"),
            ("Sensory input path", "TESTED"),
            ("Motor-pool rates recorded", "TESTED"),
            ("Neural output → actuator commands", "TESTED"),
            ("Measured actuator signs", "PARTIAL"),
            ("Stable standing", "IN PROGRESS"),
            ("Coordinated autonomous walking", "NOT DEMONSTRATED"),
            ("Unity visualization", "PLANNED"),
        ]
        self.milestone_tree = ttk.Treeview(left, columns=("state",), show="tree headings",
                                           height=10, selectmode="browse")
        self.milestone_tree.heading("#0", text="Milestone")
        self.milestone_tree.heading("state", text="Status")
        self.milestone_tree.column("#0", width=260, stretch=True)
        self.milestone_tree.column("state", width=145, stretch=False)
        for name, state in self.milestones:
            self.milestone_tree.insert("", "end", text=name, values=(state,))
        self.milestone_tree.pack(fill="both", expand=True)

        ttk.Label(
            left,
            text="Status reflects the diagnostics and progress reported so far.\n"
                 "Run tests again to refresh the displayed evidence.",
            style="CardText.TLabel", wraplength=390, justify="left"
        ).pack(anchor="w", pady=(10, 0))

        right = ttk.Frame(middle, style="Card.TFrame", padding=12)
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="DIAGNOSTIC RUNNER", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(
            right,
            text="Runs existing project scripts in a background process. No source code or model parameters are changed.",
            style="CardText.TLabel", wraplength=600
        ).pack(anchor="w", pady=(5, 10))

        buttons = ttk.Frame(right, style="Card.TFrame")
        buttons.pack(fill="x", pady=(0, 8))
        for label, filename in DIAGNOSTICS.items():
            btn = ttk.Button(buttons, text=label, command=lambda f=filename: self.run_diagnostic(f))
            btn.pack(side="left", padx=(0, 6), pady=3)

        self.run_all_button = ttk.Button(buttons, text="Run all", command=self.run_all)
        self.run_all_button.pack(side="left", padx=4, pady=3)

        self.progress = ttk.Progressbar(right, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 8))

        self.output = tk.Text(
            right, bg="#07101d", fg="#dce8f7", insertbackground="#ffffff",
            font=("Cascadia Mono", 9), wrap="word", relief="flat",
            padx=10, pady=10, height=20
        )
        self.output.pack(fill="both", expand=True)
        self.output.insert("end", "Welcome to FruitFlyAI.\n\n")
        self.output.insert("end", f"Project directory: {PROJECT_DIR}\n")
        self.output.insert("end", f"Brain directory: {BRAIN_DIR}\n\n")
        self.output.insert("end", "Choose a diagnostic above to run it and view its output here.\n")
        self.output.configure(state="disabled")

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(10, 0))
        self.project_status = ttk.Label(footer, text="Ready", style="Sub.TLabel")
        self.project_status.pack(side="left")
        ttk.Button(footer, text="Refresh file checks", command=self._refresh_project_checks).pack(side="right")

    def _append(self, text):
        self.output.configure(state="normal")
        self.output.insert("end", text)
        self.output.see("end")
        self.output.configure(state="disabled")

    def _refresh_project_checks(self):
        files = [
            "diagnose_rate_windows.py",
            "diagnose_neural_commands.py",
            "verify_coupling_signs.py",
            "compare_stability.py",
        ]
        found = [f for f in files if (PROJECT_DIR / f).exists()]
        self.banner.configure(
            text=f"PROJECT DIRECTORY FOUND  •  {len(found)}/{len(files)} diagnostic scripts present",
            fg="#86efac" if (PROJECT_DIR / "body" / "coupling.py").exists() else "#fbbf24"
        )
        self.project_status.configure(
            text=f"Last refreshed: {datetime.now().strftime('%H:%M:%S')}  |  "
                 f"coupling.py: {'found' if (PROJECT_DIR / 'body' / 'coupling.py').exists() else 'not found'}"
        )

    def run_diagnostic(self, filename):
        if self.running:
            messagebox.showinfo("Diagnostic running", "Please wait for the current diagnostic to finish.")
            return
        path = PROJECT_DIR / filename
        if not path.exists():
            messagebox.showerror(
                "Script not found",
                f"Could not find:\n{path}\n\nKeep the dashboard in the therealfly project folder, "
                "or create the requested diagnostic script first."
            )
            return
        self._start_jobs([filename])

    def run_all(self):
        if self.running:
            messagebox.showinfo("Diagnostic running", "Please wait for the current diagnostic to finish.")
            return
        existing = [f for f in DIAGNOSTICS.values() if (PROJECT_DIR / f).exists()]
        if not existing:
            messagebox.showerror("No diagnostics found", "No supported diagnostic scripts were found in this folder.")
            return
        self._start_jobs(existing)

    def _start_jobs(self, jobs):
        self.running = True
        self.run_all_button.configure(state="disabled")
        self.progress.start(10)
        self._append("\n" + "=" * 70 + "\n")
        self._append("Started at " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        self._append("Python: " + sys.executable + "\n")
        thread = threading.Thread(target=self._worker, args=(jobs,), daemon=True)
        thread.start()

    def _worker(self, jobs):
        all_ok = True
        for filename in jobs:
            path = PROJECT_DIR / filename
            self.events.put(("text", f"\n--- RUNNING: {filename} ---\n"))
            try:
                env = os.environ.copy()
                if BRAIN_DIR.exists():
                    env["PYTHONPATH"] = str(BRAIN_DIR) + os.pathsep + env.get("PYTHONPATH", "")
                proc = subprocess.Popen(
                    [sys.executable, str(path)],
                    cwd=str(PROJECT_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env
                )
                for line in proc.stdout:
                    self.events.put(("text", line))
                code = proc.wait()
                self.events.put(("text", f"\nExit code: {code}\n"))
                if code != 0:
                    all_ok = False
            except Exception as exc:
                all_ok = False
                self.events.put(("text", f"Could not run {filename}: {exc}\n"))
        self.events.put(("done", all_ok))

    def _poll_events(self):
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == "text":
                    self._append(payload)
                elif event == "done":
                    self.running = False
                    self.progress.stop()
                    self.run_all_button.configure(state="normal")
                    self.project_status.configure(
                        text=("Diagnostics finished successfully" if payload else
                              "One or more diagnostics failed; inspect the output")
                    )
                    self._append("\nFinished at " + datetime.now().strftime("%H:%M:%S") + "\n")
                    self._refresh_project_checks()
        except queue.Empty:
            pass
        self.root.after(150, self._poll_events)


def main():
    root = tk.Tk()
    FruitFlyDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
