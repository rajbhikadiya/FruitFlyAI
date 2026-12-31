"""
The knee reflex: does the measured wiring close a resistance reflex with the right sign?

Why this module exists. Stage 1 showed that the stock LIF cord under descending drive
ignites into a 45 Hz runaway that a degree-preserving scramble of its wiring reproduces
(build/cord_rhythm.json), so a walking rhythm may need central dynamics the model lacks.
A leg reflex is a simpler claim about the same wiring: the sensory neurons that measure
a joint reach that joint's motor neurons within a few synapses with a sign that resists
the displacement (Azevedo et al. 2020; Lee et al. 2025 traced the direct claw / hook to
motor neuron synapses in the FANC). This module runs the frozen preregistration
cord/PROTOCOL_REFLEX.md and nothing else: every number below is quoted from that file,
and the file's md5 is written into every result so the two cannot drift unnoticed.

Nothing here learns, trains, plans or controls. The only things that move a motor neuron
are the wiring (graph.npz as it is) and the drive the committed proprioceptive encoding
(body/proprioception.py) makes of the body's own state; the only things that move the
knee in the closed loop are the motor pools through the committed coupling
(body/coupling.py, measured signs) and the pulse. A failure is a result.

Two loops
  open   (the neurons) the standing MuJoCo fly is used as a pose generator: at every
         10 ms step the perturbed knee's qpos / qvel are SET to the prescribed ramp-and-
         hold, mj_forward is run, state() is read, the encoding turns it into Poisson
         drive, and one FlyBrainGPU runs 50 LIF steps with its state carried. No mj_step:
         a force-mode body under a silent cord folds within 0.2 s (README, smoke trial),
         and a collapsing body would be in every proprioceptor and in the baseline.
  closed (the body) the 47 other leg actuators hold the keyframe with flybody's stock
         servos, the perturbed knee alone is switched to force mode, the cord's pool
         rates drive it through the coupling, and a torque pulse displaces it; the metric
         is whether the knee returns faster with the cord in the loop than the passive
         body does. Run only if the open loop passed (section 10 of the protocol).

MEASURED (read, never typed; the source in brackets)
  the 12 femur-tibia pools, their indices and the 381 leg motor neurons  [build/motor_map.json]
  the 30 proprioceptive groups, 400 cells, their type codes             [build/proprio_map.json]
  the knee range [-1.35, 1.30] rad, standing q = 0, +q opens the knee   [body/actuators.json, build/sign_map.json]
  the sign -1 on every tibia actuator, gain 0.4 dyn cm                  [build/sign_map.json, coupling_map.json]
  the encoding's numbers at the protocol's angles (111.70 / 133.04 /
  90.36 Hz on the claw, 31.42 Hz on club and hook during the ramp)      [body/proprioception.py; checked by R0 with no brain]
  the VNC (22,743 neurons), the scramble, the RAM rule                  [cord/rhythm.py]
  dt 0.2 ms, 50 LIF steps per physics step                             [flysim.Params; body.openloop.lif_steps_per_physics_step]

CHOSEN (cord/PROTOCOL_REFLEX.md, frozen 2026-09-13 before any datum; the reasons are there)
  18 degrees at 180 degrees/s: rest 300, ramp 100, hold 300, return 100, rest 300 ms;
  windows REST 100-300, RAMP 300-400, HOLD 450-700, POST 900-1100 ms; legs T1/T2/T3 left;
  seeds 0-5; conditions REAL / SCRAMBLED / SILENT / SILENT-SCRAMBLED; arms STANDING
  (primary), LOCAL, V2; the statistic D, D0, R with the quadrature SE and the 2 SE rule;
  R1 on >= 2 of 3 legs per direction, R2 locality, R3 scramble passes <= 1 of 6, R4 no
  ignition (VNC active fraction < 0.10 in any HOLD step, HOLD rate < 4 x REST + 0.5 Hz);
  the named outcomes NOT EVALUABLE / PASS / ONE-SIDED / FAIL in that order; the closed
  loop's pulse ladder, 50 ms pulse, windows and C0-C3.

Implementation choices that the protocol left open (disclosed here and in the result)
  batching   the cases of one seed that share one wiring (six leg x direction cases and
             the silent baseline) run as the columns of FlyBrainGPU.run_batch, one
             column per case; a column equals run() spike for spike (flysim_gpu.py), so
             this is a speed-up, not a change of the experiment. A brain without
             run_batch (flysim.FlyBrain, --brain numpy) runs the columns one by one.
  R0 others  "every other group's rate is constant" is read as every group not on the
             perturbed leg: that leg's campaniform group changes with the touch force,
             which the protocol names as the confound it records, and its hair plate
             reads the unmoved coxa.
  SILENT in LOCAL  section 5 says the silent trial of the LOCAL arm drives "the perturbed
             leg named for the case" at its standing rates, which is one silent trial per
             tested leg (3 per seed), while section 5's count assumes one; the per-leg
             reading is implemented (the count becomes 108, not 84) and is listed under
             deviations in the result.
  V2         cord/brain_props.py builds every switch off by default (that is the stock
             brain); the v2 values are PROTOCOL_V2.md's (1.4 ms delay; f = 0.78, 893 ms),
             a separate workflow's protocol. The V2 arm therefore runs only when its
             switches are given on the command line (--v2 delay_ms=1.4), on the same
             loaded brain (one brain per process), and is otherwise reported as not run.
  PASSIVE    the closed loop's PASSIVE condition holds the cord's ctrl at 0, so the brain
             is not stepped in it (the body's trajectory is the same either way).

Run:   py -m body.reflex [--brain cuda|numpy] [--arms STANDING LOCAL] [--seeds 0 1 2 3 4 5]
                         [--legs T1_left T2_left T3_left] [--no-r5] [--closed] [--v2 delay_ms=1.4]
       py -m body.reflex --quick        two seeds, T1 left, STANDING only: a smoke of the
                                        apparatus, written under build/reflex_quick_*, never a result
       py -m body.reflex --analyze      the json and figures from the saved npz, no brain
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from body.openloop import (FLYBRAIN_ROOT, MIN_FREE_RAM_GB, _describe, free_ram_gb,
                           lif_steps_per_physics_step, vnc_mask, wired)

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
PROTOCOL = ROOT / "cord" / "PROTOCOL_REFLEX.md"
MOTOR_MAP = BUILD / "motor_map.json"
GRAPH = FLYBRAIN_ROOT / "build" / "graph.npz"
RESULT_OPEN = BUILD / "reflex_openloop.json"
RESULT_CLOSED = BUILD / "reflex_closedloop.json"
FIGURE = BUILD / "reflex.png"                 # the task's name for the open-loop figure
FIGURE_OPEN = BUILD / "reflex_openloop.png"   # the protocol's name; the same image
FIGURE_CLOSED = BUILD / "reflex_closedloop.png"
LOG_PATH = BUILD / "reflex_run.log"

# ---- preregistered constants (cord/PROTOCOL_REFLEX.md; fixed before any datum) -------------
PHYSICS_DT_S = 0.010
AMPLITUDE_RAD = math.radians(18.0)            # 0.314159...
RAMP_S, HOLD_S, RETURN_S = 0.100, 0.300, 0.100
REST_BEFORE_S, REST_AFTER_S = 0.300, 0.300
WINDOWS_S = OrderedDict([("REST", (0.100, 0.300)), ("RAMP", (0.300, 0.400)),
                         ("HOLD", (0.450, 0.700)), ("POST", (0.900, 1.100))])
LEG6 = ("T1_left", "T1_right", "T2_left", "T2_right", "T3_left", "T3_right")
LEGS_TESTED = ("T1_left", "T2_left", "T3_left")
DIRECTIONS = ("EXT", "FLEX")
DIRECTION_SIGN = OrderedDict([("EXT", 1.0), ("FLEX", -1.0)])   # MEASURED: +q opens the knee
SEEDS = (0, 1, 2, 3, 4, 5)
CONDITIONS = ("REAL", "SCRAMBLED", "SILENT", "SILENT-SCRAMBLED")
ARMS = ("STANDING", "LOCAL", "V2")
SE_MULTIPLE = 2.0
R1_MIN_LEGS = 2
R3_MAX_SCRAMBLED_PASSING = 1
R4_ACTIVE_FRACTION = 0.10
R4_RATE_MULTIPLE = 4.0
R4_RATE_OFFSET_HZ = 0.5
R0_TOL_HZ = 0.01
R0_PROTOCOL_HZ = OrderedDict(claw_rest=111.70, claw_hold_EXT=133.04, claw_hold_FLEX=90.36, clubhook_ramp=31.42)
R5_LEGS = ("T2_left", "T3_left")
R5_GROUPS = OrderedDict([("claw_SNpp50", ("claw", ("SNpp50",))), ("claw_SNpp51", ("claw", ("SNpp51",))),
                         ("hook_SNpp39", ("hook", ("SNpp39",))), ("hook_SNpp41", ("hook", ("SNpp41",))),
                         ("club_all", ("club", None))])
LATENCY_SD_MULTIPLE = 3.0
SETTLE_S = 0.100
FECO_ORGANS = ("claw", "club", "hook")
# closed loop
CL_PULSE_S = 0.050
CL_LADDER = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
CL_TARGET_RAD = AMPLITUDE_RAD
CL_MIN_REACH_RAD = 0.10
CL_REST_S, CL_TRIAL_S, CL_CALIBRATION_S = 0.300, 0.800, 0.350
CL_WINDOWS_S = OrderedDict([("PRE", (0.200, 0.300)), ("PULSE", (0.300, 0.350)),
                            ("C0", (0.300, 0.450)), ("C1", (0.350, 0.650))])
CL_HEIGHT_FRACTION = 0.70
CL_MIN_LEGS = 2
CL_PEAK_FALL_FRACTION = 0.25
VERDICTS = ("NOT EVALUABLE", "PASS", "ONE-SIDED", "FAIL", "NOT RUN")

DEVIATIONS = [
    OrderedDict(date="2026-09-13", where="section 5, SILENT in the LOCAL arm",
                preregistered="SILENT 6 trials per arm; 'in SILENT-LOCAL the perturbed leg named for the case is driven at its standing rates'",
                implemented="one SILENT (and one SILENT-SCRAMBLED) trial per tested leg and seed in LOCAL, the named leg driven at its standing rates; 108 trials in LOCAL instead of 84",
                why="a single silent trial cannot drive the FeCO of three different legs; the sentence, not the count, is the experiment",
                both_readings="the count is the only thing that changes; every D0 of the LOCAL arm is the leg's own baseline"),
    OrderedDict(date="2026-09-13", where="section 8, R0 'every other group's rate is constant'",
                preregistered="every other group's rate is constant over the trial in the STANDING arm",
                implemented="every group not on the perturbed leg is constant to 0.01 Hz; the perturbed leg's campaniform group follows the touch force, which R0 records as the named confound",
                why="the protocol itself says the perturbed leg's touch force changes with the perturbation and is recorded; its campaniform rate is that force times 200 / 0.966",
                both_readings="the perturbed leg's campaniform REST and HOLD rates are written next to the touch force so the strict reading can be applied"),
    OrderedDict(date="2026-09-13", where="section 8, R0 'every other group's rate is constant' (found in the apparatus smoke, one 0.4 s trial, before any protocol run)",
                preregistered="every other group's rate is constant over the trial to 0.01 Hz",
                implemented="R0.passed is the strict reading (every group off the perturbed leg constant to 0.01 Hz); R0.passed_excluding_contact is the same with the six campaniform (contact) groups left out; both are written, the arm's verdict is computed either way and the result says whether the strict reading voids it",
                why="posing one knee changes the touch forces the constraint solver assigns to the OTHER claws by about 0.1 % (0.28 -> 0.28 dyn), which the encoding turns into 0.08 Hz on their campaniform groups; the clause was written for inputs that do not move, and the touch sensors are a property of the apparatus that only a run shows",
                both_readings="R0.passed (strict) and R0.passed_excluding_contact, with every varying group and its span in Hz under R0.rows"),
]

CONSTANTS = OrderedDict([
    ("physics_dt_s", PHYSICS_DT_S), ("amplitude_rad", AMPLITUDE_RAD), ("amplitude_deg", 18.0),
    ("ramp_s", RAMP_S), ("hold_s", HOLD_S), ("return_s", RETURN_S),
    ("rest_before_s", REST_BEFORE_S), ("rest_after_s", REST_AFTER_S),
    ("velocity_rad_s", AMPLITUDE_RAD / RAMP_S), ("velocity_deg_s", 180.0),
    ("windows_s", OrderedDict((k, list(v)) for k, v in WINDOWS_S.items())),
    ("legs_tested", list(LEGS_TESTED)), ("directions", list(DIRECTIONS)),
    ("direction_sign", OrderedDict(DIRECTION_SIGN)), ("seeds", list(SEEDS)),
    ("conditions", list(CONDITIONS)), ("arms", list(ARMS)),
    ("scramble", "cord.rhythm.scramble_vnc_targets on cord.rhythm.vnc_mask, rng (seed, 1), via body.openloop.wired"),
    ("se_multiple", SE_MULTIPLE), ("r1_min_legs", R1_MIN_LEGS),
    ("r3_max_scrambled_passing", R3_MAX_SCRAMBLED_PASSING),
    ("r4_active_fraction", R4_ACTIVE_FRACTION), ("r4_rate_multiple", R4_RATE_MULTIPLE),
    ("r4_rate_offset_hz", R4_RATE_OFFSET_HZ),
    ("r0_tol_hz", R0_TOL_HZ), ("r0_protocol_hz", R0_PROTOCOL_HZ),
    ("r5_legs", list(R5_LEGS)), ("r5_groups", OrderedDict((k, [v[0], list(v[1]) if v[1] else "all"]) for k, v in R5_GROUPS.items())),
    ("latency_rule", f"first step from ramp onset at which the flexor pool's step rate exceeds its REST mean + {LATENCY_SD_MULTIPLE:g} REST SD"),
    ("statistic", "D = [F - E]_HOLD - [F - E]_REST per trial; R = mean_s D - mean_s D0; SE = sqrt(SD(D)^2/n + SD(D0)^2/n)"),
    ("pass_rule", "R1-EXT on >= 2 of 3 legs AND R1-FLEX on >= 2 of 3 legs AND R2 AND R3 AND R4; outcomes in order NOT EVALUABLE, PASS, ONE-SIDED, FAIL"),
    ("closed_loop", OrderedDict([
        ("pulse_s", CL_PULSE_S), ("ladder", list(CL_LADDER)), ("target_rad", CL_TARGET_RAD),
        ("min_reach_rad", CL_MIN_REACH_RAD), ("rest_s", CL_REST_S), ("trial_s", CL_TRIAL_S),
        ("calibration_s", CL_CALIBRATION_S), ("windows_s", OrderedDict((k, list(v)) for k, v in CL_WINDOWS_S.items())),
        ("height_fraction", CL_HEIGHT_FRACTION), ("min_legs", CL_MIN_LEGS),
        ("c1", "X = mean over 350-650 ms of |q - q_pre|; pass when mean_s X_CORD < X_PASSIVE by more than 2 SE"),
        ("passive", "the cord's ctrl held at 0; the brain is not stepped (the body is deterministic)"),
    ])),
    ("batching", "the cases of one seed sharing one wiring are the columns of run_batch (one column = one run, spike for spike)"),
    ("deviations", DEVIATIONS),
])


# ---- names ----------------------------------------------------------------------------------

def leg_parts(leg6: str):
    """'T1_left' -> ('T1', 'left')."""
    L, S = str(leg6).split("_", 1)
    if L not in ("T1", "T2", "T3") or S not in ("left", "right"):
        raise ValueError(f"not a leg name: {leg6!r}")
    return L, S


def short_leg(leg6: str) -> str:
    """'T1_left' -> 'T1L' (the motor map's and the touch sensors' spelling)."""
    L, S = leg_parts(leg6)
    return f"{L}{S[0].upper()}"


def contra(leg6: str) -> str:
    """The homologous leg of the other side."""
    L, S = leg_parts(leg6)
    return f"{L}_{'right' if S == 'left' else 'left'}"


def knee_joint(leg6: str) -> str:
    """The knee's joint name, which is also its actuator name in the flybody model."""
    return f"tibia_{leg6}"


def feco_keys(leg6: str) -> list:
    """The three FeCO group keys of a leg as build/proprio_map.json spells them."""
    return [f"{leg6}/chordotonal_{organ}/{'position' if organ == 'claw' else 'velocity'}" for organ in FECO_ORGANS]


# ---- the perturbation schedule ---------------------------------------------------------------

@dataclass(frozen=True)
class Schedule:
    """
    Ramp-and-hold of one knee on a 10 ms grid. The defaults are the protocol's; another
    instance exists only for the apparatus smoke (never for a result). Everything is in
    whole steps, so q and qvel at step k are exact and the windows are half-open step
    ranges: step k covers [k dt, (k + 1) dt).
    """
    rest_before_s: float = REST_BEFORE_S
    ramp_s: float = RAMP_S
    hold_s: float = HOLD_S
    return_s: float = RETURN_S
    rest_after_s: float = REST_AFTER_S
    amplitude_rad: float = AMPLITUDE_RAD
    dt_s: float = PHYSICS_DT_S
    windows_s: tuple = tuple(WINDOWS_S.items())

    def _steps(self, seconds: float) -> int:
        n = seconds / self.dt_s
        k = int(round(n))
        if abs(n - k) > 1e-6 or k < 0:
            raise ValueError(f"{seconds} s is not a whole number of {self.dt_s} s steps")
        return k

    @property
    def marks(self) -> tuple:
        """(ramp start, hold start, return start, rest start) in steps."""
        k0 = self._steps(self.rest_before_s)
        k1 = k0 + self._steps(self.ramp_s)
        k2 = k1 + self._steps(self.hold_s)
        k3 = k2 + self._steps(self.return_s)
        return k0, k1, k2, k3

    @property
    def n_steps(self) -> int:
        return self.marks[3] + self._steps(self.rest_after_s)

    @property
    def trial_s(self) -> float:
        return self.n_steps * self.dt_s

    @property
    def velocity_rad_s(self) -> float:
        return self.amplitude_rad / self.ramp_s if self.ramp_s > 0 else 0.0

    def trajectory(self, direction: str | None):
        """(q, qvel) at t_k = k dt for k = 0..n-1; zeros when direction is None (a silent case)."""
        n = self.n_steps
        q = np.zeros(n)
        qd = np.zeros(n)
        if direction is None:
            return q, qd
        s = DIRECTION_SIGN[direction]
        k0, k1, k2, k3 = self.marks
        A, v = s * self.amplitude_rad, s * self.velocity_rad_s
        for k in range(k0, k1):
            q[k] = A * (k - k0) / (k1 - k0)
            qd[k] = v
        q[k1:k2] = A
        for k in range(k2, k3):
            q[k] = A * (k3 - k) / (k3 - k2)
            qd[k] = -v
        return q, qd

    def windows(self) -> OrderedDict:
        """name -> (k0, k1) half-open step range, checked to lie inside the trial."""
        out = OrderedDict()
        for name, (a, b) in self.windows_s:
            k0, k1 = self._steps(a), self._steps(b)
            if not 0 <= k0 < k1 <= self.n_steps:
                raise ValueError(f"window {name} [{a}, {b}) s lies outside the {self.trial_s:.2f} s trial")
            out[name] = (k0, k1)
        return out

    def phase(self, k: int) -> str:
        k0, k1, k2, k3 = self.marks
        return "rest" if k < k0 else "ramp" if k < k1 else "hold" if k < k2 else "return" if k < k3 else "rest"

    def to_json(self) -> OrderedDict:
        return OrderedDict([
            ("rest_before_s", self.rest_before_s), ("ramp_s", self.ramp_s), ("hold_s", self.hold_s),
            ("return_s", self.return_s), ("rest_after_s", self.rest_after_s), ("amplitude_rad", self.amplitude_rad),
            ("dt_s", self.dt_s), ("windows_s", OrderedDict((k, list(v)) for k, v in self.windows_s)),
            ("n_steps", self.n_steps), ("marks_steps", list(self.marks)),
        ])

    @classmethod
    def from_json(cls, d: dict) -> "Schedule":
        return cls(rest_before_s=float(d["rest_before_s"]), ramp_s=float(d["ramp_s"]), hold_s=float(d["hold_s"]),
                   return_s=float(d["return_s"]), rest_after_s=float(d["rest_after_s"]),
                   amplitude_rad=float(d["amplitude_rad"]), dt_s=float(d["dt_s"]),
                   windows_s=tuple((k, tuple(float(x) for x in v)) for k, v in d["windows_s"].items()))


DEFAULT_SCHEDULE = Schedule()


@dataclass(frozen=True)
class PulseSchedule:
    """The closed loop's timeline: rest, a 50 ms torque pulse, observation; windows in steps."""
    rest_s: float = CL_REST_S
    pulse_s: float = CL_PULSE_S
    trial_s: float = CL_TRIAL_S
    dt_s: float = PHYSICS_DT_S
    windows_s: tuple = tuple(CL_WINDOWS_S.items())

    def _steps(self, seconds: float) -> int:
        n = seconds / self.dt_s
        k = int(round(n))
        if abs(n - k) > 1e-6 or k < 0:
            raise ValueError(f"{seconds} s is not a whole number of {self.dt_s} s steps")
        return k

    @property
    def n_steps(self) -> int:
        return self._steps(self.trial_s)

    @property
    def pulse_steps(self) -> tuple:
        k0 = self._steps(self.rest_s)
        return k0, k0 + self._steps(self.pulse_s)

    def pulse_on(self, k: int) -> bool:
        k0, k1 = self.pulse_steps
        return k0 <= k < k1

    def windows(self) -> OrderedDict:
        out = OrderedDict()
        for name, (a, b) in self.windows_s:
            k0, k1 = self._steps(a), self._steps(b)
            if not 0 <= k0 < k1 <= max(self.n_steps, k1):
                raise ValueError(f"window {name} is empty")
            out[name] = (k0, min(k1, self.n_steps))
        return out

    def to_json(self) -> OrderedDict:
        return OrderedDict([("rest_s", self.rest_s), ("pulse_s", self.pulse_s), ("trial_s", self.trial_s),
                            ("dt_s", self.dt_s), ("windows_s", OrderedDict((k, list(v)) for k, v in self.windows_s)),
                            ("n_steps", self.n_steps), ("pulse_steps", list(self.pulse_steps))])


DEFAULT_PULSE = PulseSchedule()
CALIBRATION_PULSE = PulseSchedule(trial_s=CL_CALIBRATION_S)


# ---- the motor pools of the stage-0 map --------------------------------------------------------

class Pools:
    """
    The leg motor neurons of build/motor_map.json: all 381 (sorted, the brain's `leg`
    record), the femur-tibia flexor / extensor pool of each leg (section 6 of the
    protocol) and every joint's neurons per leg, for the reported spread. Built from the
    document, so a test can hand it a synthetic one.
    """

    def __init__(self, doc: dict, source=None, md5=None):
        from body.coupling import SIDE_ALIASES
        legs = [e for e in doc["motor_neurons"] if e.get("class") == "leg"]
        self.leg = np.array(sorted(int(e["index"]) for e in legs), dtype=np.int64)
        self._pos = {int(i): p for p, i in enumerate(self.leg)}
        self.knee = OrderedDict()
        self.joints = OrderedDict()
        for leg6 in LEG6:
            L, S = leg_parts(leg6)
            mine = [e for e in legs if e.get("leg") == L and SIDE_ALIASES.get(str(e.get("side"))) == SIDE_ALIASES[S]]
            for grp in ("flexor", "extensor"):
                self.knee[(leg6, grp)] = np.array(sorted(
                    int(e["index"]) for e in mine if e.get("joint") == "femur-tibia" and e.get("muscle_group") == grp),
                    dtype=np.int64)
            by = OrderedDict()
            for e in mine:
                by.setdefault(str(e.get("joint")), []).append(int(e["index"]))
            self.joints[leg6] = OrderedDict((j, np.array(sorted(v), dtype=np.int64)) for j, v in sorted(by.items()))
        self.source = str(source) if source else "in-memory"
        self.md5 = md5

    @classmethod
    def load(cls, path: Path = MOTOR_MAP) -> "Pools":
        raw = Path(path).read_bytes()
        return cls(json.loads(raw.decode("utf-8")), path, hashlib.md5(raw).hexdigest())

    def positions(self, idx) -> np.ndarray:
        return np.array([self._pos[int(i)] for i in np.asarray(idx).ravel()], dtype=np.int64)

    def pool_rate(self, leg_rates, leg6: str, group: str) -> np.ndarray:
        """Per-step pool-mean Hz of one knee pool from the (n_steps, 381) leg record; zeros for an empty pool."""
        idx = self.knee[(leg6, group)]
        lr = np.asarray(leg_rates, dtype=np.float64)
        if len(idx) == 0:
            return np.zeros(lr.shape[0])
        return lr[:, self.positions(idx)].mean(axis=1)

    def to_json(self) -> OrderedDict:
        return OrderedDict([
            ("source", self.source), ("md5", self.md5), ("n_leg_motor_neurons", int(len(self.leg))),
            ("knee", OrderedDict((f"{short_leg(l)} {g}", OrderedDict(n=int(len(v)), indices=[int(i) for i in v]))
                                 for (l, g), v in self.knee.items())),
        ])


# ---- the body as a pose generator (open loop) ------------------------------------------------

class KinematicPoser:
    """
    body.mujoco_body.MujocoBody used only to make states: keyframe, one joint's qpos and
    qvel set, mj_forward, state(). No mj_step is ever called through this class, so the
    only thing that changes between steps is the knee the protocol moves. `pose(None, ...)`
    is the untouched standing pose (the silent baseline).
    """

    def __init__(self, body):
        import mujoco
        self.mujoco = mujoco
        self.body = body
        self._addr = {}
        self.n_forward = 0

    def addr(self, joint: str):
        if joint not in self._addr:
            m = self.body.model
            j = self.mujoco.mj_name2id(m, self.mujoco.mjtObj.mjOBJ_JOINT, joint)
            if j < 0:
                raise KeyError(f"no joint named {joint!r}")
            self._addr[joint] = (int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))
        return self._addr[joint]

    def reset(self) -> None:
        self.body.reset()

    def pose(self, joint: str | None, q: float, qd: float) -> dict:
        self.body.reset()
        if joint is not None:
            qa, da = self.addr(joint)
            self.body.data.qpos[qa] = float(q)
            self.body.data.qvel[da] = float(qd)
            self.mujoco.mj_forward(self.body.model, self.body.data)
            self.n_forward += 1
        return self.body.state()

    def describe(self) -> OrderedDict:
        return OrderedDict(kind="kinematic: keyframe + one joint set + mj_forward, no mj_step",
                           body=_describe(self.body))


def touch_vector(state: dict) -> np.ndarray:
    """The six claw touch forces in LEG6 order from state()['contacts'] (keys 'T1L', 'T1_left', ...)."""
    from body.proprioception import parse_leg_side
    out = np.zeros(6)
    contacts = state.get("contacts") or {}
    if isinstance(contacts, dict):
        for k, v in contacts.items():
            ls = parse_leg_side(str(k))
            if ls is not None:
                try:
                    out[LEG6.index(f"{ls[0]}_{ls[1]}")] = float(v)
                except (TypeError, ValueError):
                    pass
    else:
        seq = list(contacts)
        out[: len(seq)] = [float(x) for x in seq[:6]]
    return out


# ---- what is driven: the arms' selections ---------------------------------------------------

@dataclass
class Case:
    """One trial's identity and its drive: which groups (with which indices) are driven."""
    condition: str
    leg: str | None
    direction: str | None
    selection: tuple          # ((group key, index array), ...)
    label: str = ""           # R5 sub-group, else ""

    @property
    def perturbed(self) -> bool:
        return self.direction is not None

    @property
    def scrambled(self) -> bool:
        return "SCRAMBLED" in self.condition

    @property
    def name(self) -> str:
        parts = [self.condition, self.leg or "-", self.direction or "-"]
        if self.label:
            parts.append(self.label)
        return "/".join(parts)


def groups_of(proprio) -> OrderedDict:
    return OrderedDict((g.key, g) for g in proprio.groups)


def selection(proprio, arm: str, leg6: str | None = None) -> tuple:
    """STANDING: every group; LOCAL: the perturbed leg's claw, club and hook groups only."""
    gm = groups_of(proprio)
    if arm in ("STANDING", "V2"):
        return tuple((k, np.asarray(g.indices, dtype=np.int64)) for k, g in gm.items())
    if arm == "LOCAL":
        if leg6 is None:
            raise ValueError("the LOCAL arm needs a leg")
        return tuple((k, np.asarray(gm[k].indices, dtype=np.int64)) for k in feco_keys(leg6) if k in gm)
    raise ValueError(f"unknown arm {arm!r}")


def selection_r5(proprio, brain, leg6: str, label: str) -> tuple:
    """One FeCO sub-population of one leg: the group's cells whose MANC type code (brain.types) is in the list."""
    organ, codes = R5_GROUPS[label]
    key = f"{leg6}/chordotonal_{organ}/{'position' if organ == 'claw' else 'velocity'}"
    gm = groups_of(proprio)
    if key not in gm:
        return ()
    idx = np.asarray(gm[key].indices, dtype=np.int64)
    if codes is not None:
        types = np.asarray(brain.types).astype(str)[idx]
        idx = idx[np.isin(types, list(codes))]
    return ((key, idx),) if len(idx) else ()


def drive_from(rates: dict, sel: tuple) -> dict:
    """The FlyBrain drive dict: {tuple(indices): Hz} for the selected groups present in this state's rates."""
    out = {}
    for key, idx in sel:
        r = rates.get(key)
        if r is None or len(idx) == 0:
            continue
        out[tuple(int(i) for i in idx)] = float(r)
    return out


def open_cases(arm: str, proprio, legs=LEGS_TESTED, directions=DIRECTIONS, scrambled: bool = False) -> list:
    """The cases of one seed on one wiring: leg x direction, then the silent baseline(s)."""
    cond = "SCRAMBLED" if scrambled else "REAL"
    silent = "SILENT-SCRAMBLED" if scrambled else "SILENT"
    cases = []
    for leg in legs:
        for d in directions:
            cases.append(Case(cond, leg, d, selection(proprio, arm, leg)))
    if arm == "LOCAL":
        for leg in legs:
            cases.append(Case(silent, leg, None, selection(proprio, "LOCAL", leg)))
    else:
        cases.append(Case(silent, None, None, selection(proprio, arm)))
    return cases


def r5_cases(proprio, brain, legs=R5_LEGS) -> list:
    """REAL wiring, EXT only, one sub-population at a time, with its own silent baseline."""
    cases = []
    for leg in legs:
        for label in R5_GROUPS:
            sel = selection_r5(proprio, brain, leg, label)
            cases.append(Case("REAL", leg, "EXT", sel, label))
            cases.append(Case("SILENT", leg, None, sel, label))
    return cases


# ---- the open-loop runner ------------------------------------------------------------------------

def run_columns(brain, drives, steps: int, record: dict, seed: int, states: list) -> list:
    """B runs on one wiring: run_batch when the brain has it (one column each), else run() in turn."""
    rb = getattr(brain, "run_batch", None)
    if rb is not None and len(drives) > 1:
        return rb(list(drives), int(steps), record=record, seeds=[int(seed)] * len(drives), states=list(states))
    return [brain.run(d, int(steps), record=record, seed=int(seed), state=s) for d, s in zip(drives, states)]


def run_open_batch(brain, poser, proprio, pools: Pools, vnc_idx, cases: list, seed: int, arm: str = "STANDING",
                   schedule: Schedule = DEFAULT_SCHEDULE, verbose: bool = False, log=None) -> list:
    """
    The cases of one seed on the wiring the brain currently holds (the caller scrambles
    with body.openloop.wired). Per 10 ms step and per case: the knee posed at the
    prescribed q and qvel, the encoding's rates of every group recorded, the case's
    selection driven, 50 LIF steps with the state carried. Returns one record per case
    with the per-step arrays of section 6.
    """
    n = schedule.n_steps
    lif = lif_steps_per_physics_step(brain, schedule.dt_s)
    record = OrderedDict(leg=np.asarray(pools.leg, dtype=np.int64), vnc=np.asarray(vnc_idx, dtype=np.int64))
    group_keys = [g.key for g in proprio.groups]
    recs = []
    for c in cases:
        q, qd = schedule.trajectory(c.direction)
        recs.append(OrderedDict([
            ("arm", arm), ("condition", c.condition), ("leg", c.leg), ("direction", c.direction),
            ("seed", int(seed)), ("label", c.label),
            ("driven_groups", [k for k, idx in c.selection if len(idx)]),
            ("driven_cells", int(sum(len(idx) for _, idx in c.selection))),
            ("q", q), ("qvel", qd),
            ("leg_rates", np.zeros((n, len(pools.leg)), dtype=np.float32)),
            ("vnc_rate", np.zeros(n)), ("vnc_active", np.zeros(n, dtype=np.int64)),
            ("proprio_rates", np.zeros((n, len(group_keys)))), ("touch", np.zeros((n, 6))),
            ("body_height", np.full(n, np.nan)), ("drive_cells", np.zeros(n, dtype=np.int64)),
            ("wall_s", np.zeros(n)),
            ("n_vnc", int(len(vnc_idx))), ("group_keys", list(group_keys)),
        ]))
    states = [None] * len(cases)
    joints = [knee_joint(c.leg) if c.perturbed else None for c in cases]
    poser.reset()
    t_start = time.time()
    for k in range(n):
        t0 = time.time()
        drives = []
        for b, c in enumerate(cases):
            r = recs[b]
            st = poser.pose(joints[b], float(r["q"][k]), float(r["qvel"][k]))
            rates = proprio.rates(st)
            r["proprio_rates"][k] = [float(rates.get(key, 0.0)) for key in group_keys]
            r["touch"][k] = touch_vector(st)
            r["body_height"][k] = float(st.get("body_height", np.nan))
            d = drive_from(rates, c.selection)
            r["drive_cells"][k] = sum(len(kk) for kk in d)
            drives.append(d)
        outs = run_columns(brain, drives, lif, record, seed, states)
        for b, out in enumerate(outs):
            states[b] = out["_state"]
            recs[b]["leg_rates"][k] = np.asarray(out["leg"], dtype=np.float32)
            v = np.asarray(out["vnc"], dtype=np.float64)
            recs[b]["vnc_rate"][k] = float(v.mean()) if v.size else 0.0
            recs[b]["vnc_active"][k] = int((v > 0).sum())
        wall = time.time() - t0
        for r in recs:
            r["wall_s"][k] = wall
        if verbose and (k + 1) % 10 == 0:
            fr = recs[0]["vnc_active"][k] / max(1, len(vnc_idx))
            msg = (f"  {arm} seed {seed} step {k + 1}/{n} ({schedule.phase(k)}): {wall * 1000:.0f} ms/step, "
                   f"{len(cases)} columns, VNC active {fr:.4f} (case 0), {time.time() - t_start:.0f} s")
            (log or print)(msg)
    for r in recs:
        r["seconds_wall"] = round(time.time() - t_start, 2)
    return recs


def run_arm(brain, poser, proprio, pools: Pools, vnc_idx, arm: str, seeds=SEEDS, legs=LEGS_TESTED,
            schedule: Schedule = DEFAULT_SCHEDULE, verbose: bool = True, log=None) -> list:
    """Every (condition, seed) of one arm: REAL + SILENT on the measured wiring, then SCRAMBLED + SILENT-SCRAMBLED per seed."""
    recs = []
    for seed in seeds:
        for scrambled in (False, True):
            cases = open_cases(arm, proprio, legs, scrambled=scrambled)
            t0 = time.time()
            with wired(brain, "SCRAMBLED" if scrambled else "REAL", seed):
                recs += run_open_batch(brain, poser, proprio, pools, vnc_idx, cases, seed, arm=arm,
                                       schedule=schedule, verbose=verbose, log=log)
            if log or verbose:
                (log or print)(f"{arm} seed {seed} {'SCRAMBLED' if scrambled else 'REAL'}: {len(cases)} trials in "
                               f"{time.time() - t0:.1f} s")
    return recs


def run_r5(brain, poser, proprio, pools: Pools, vnc_idx, seeds=SEEDS, legs=R5_LEGS,
           schedule: Schedule = DEFAULT_SCHEDULE, verbose: bool = True, log=None) -> list:
    """The exploratory decomposition: REAL wiring only, EXT only, one sub-population at a time."""
    recs = []
    cases = r5_cases(proprio, brain, legs)
    for seed in seeds:
        t0 = time.time()
        recs += run_open_batch(brain, poser, proprio, pools, vnc_idx, cases, seed, arm="R5",
                               schedule=schedule, verbose=verbose, log=log)
        if log or verbose:
            (log or print)(f"R5 seed {seed}: {len(cases)} trials in {time.time() - t0:.1f} s")
    return recs


# ---- files -------------------------------------------------------------------------------------------

_ARRAY_FIELDS = ("q", "qvel", "leg_rates", "vnc_rate", "vnc_active", "proprio_rates", "touch",
                 "body_height", "drive_cells", "wall_s")
_META_FIELDS = ("arm", "condition", "leg", "direction", "seed", "label", "driven_groups", "driven_cells",
                "n_vnc", "group_keys", "seconds_wall")


def npz_path(arm: str, build_dir: Path = BUILD, prefix: str = "reflex_openloop") -> Path:
    return Path(build_dir) / f"{prefix}_{arm}.npz"


def save_open_npz(recs: list, path: Path, pools: Pools, schedule: Schedule = DEFAULT_SCHEDULE) -> Path:
    """Every trial's per-step arrays under t<i>__<field>, plus the trial table and the schedule as JSON; no pickles."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = OrderedDict()
    table = []
    for i, r in enumerate(recs):
        for f in _ARRAY_FIELDS:
            arrays[f"t{i}__{f}"] = np.asarray(r[f])
        table.append(OrderedDict((f, r.get(f)) for f in _META_FIELDS))
    arrays["trials_json"] = np.array(json.dumps(table))
    arrays["schedule_json"] = np.array(json.dumps(schedule.to_json()))
    arrays["leg_index"] = np.asarray(pools.leg, dtype=np.int64)
    arrays["pools_json"] = np.array(json.dumps(pools.to_json()))
    np.savez_compressed(path, **arrays)
    return path


def load_open_npz(path: Path):
    """(recs, schedule) back from save_open_npz's file."""
    recs = []
    with np.load(Path(path), allow_pickle=False) as z:
        table = json.loads(str(z["trials_json"]))
        schedule = Schedule.from_json(json.loads(str(z["schedule_json"])))
        for i, meta in enumerate(table):
            r = OrderedDict(meta)
            for f in _ARRAY_FIELDS:
                r[f] = z[f"t{i}__{f}"]
            recs.append(r)
    return recs, schedule


def file_md5(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protocol_md5() -> str | None:
    return file_md5(PROTOCOL)


# ---- per-trial summary ------------------------------------------------------------------------------

def window_mean(x, w) -> float:
    k0, k1 = w
    x = np.asarray(x, dtype=np.float64)
    return float(x[k0:k1].mean()) if k1 > k0 else float("nan")


def expected_rates(schedule: Schedule = DEFAULT_SCHEDULE, knee_range=None) -> OrderedDict:
    """
    What the committed encoding makes of the protocol's angles, computed from
    body.proprioception's own functions on the measured knee range (never typed):
    the R0 reference. The protocol quotes them to 0.01 Hz; a test holds the two equal.
    """
    from body.proprioception import measured_ranges, position_rate, velocity_rate
    if knee_range is None:
        knee_range = measured_ranges().get("tibia_T1_left", (-1.35, 1.3))
    lo, hi = float(knee_range[0]), float(knee_range[1])
    A = schedule.amplitude_rad
    return OrderedDict([
        ("knee_range", [lo, hi]),
        ("claw_rest", float(position_rate(0.0, lo, hi))),
        ("claw_hold_EXT", float(position_rate(+A, lo, hi))),
        ("claw_hold_FLEX", float(position_rate(-A, lo, hi))),
        ("clubhook_ramp", float(velocity_rate(schedule.velocity_rad_s))),
    ])


def _latency_ms(F, schedule: Schedule) -> float | None:
    """First step from ramp onset at which the flexor pool's step rate exceeds REST mean + 3 REST SD, in ms."""
    W = schedule.windows()
    k0, k1 = W["REST"]
    rest = np.asarray(F[k0:k1], dtype=np.float64)
    thr = rest.mean() + LATENCY_SD_MULTIPLE * rest.std(ddof=0)
    onset = schedule.marks[0]
    above = np.flatnonzero(np.asarray(F[onset:], dtype=np.float64) > thr)
    return float(above[0] * schedule.dt_s * 1000.0) if len(above) else None


def trial_summary(rec: dict, pools: Pools, schedule: Schedule = DEFAULT_SCHEDULE,
                  expected: dict | None = None, tol: float = R0_TOL_HZ) -> OrderedDict:
    """
    One trial reduced to the numbers the metrics use: the flexor and extensor pool-mean
    rate of every leg in every window, the VNC's rate and active fraction, the apparatus
    check (R0) on the commanded rates, the latency and the per-joint spread of the
    perturbed leg. Pure function of the record, so --analyze re-derives it.
    """
    W = schedule.windows()
    leg_rates = np.asarray(rec["leg_rates"], dtype=np.float64)
    out = OrderedDict((f, rec.get(f)) for f in ("arm", "condition", "leg", "direction", "seed", "label"))
    out["pools"] = OrderedDict()
    for leg6 in LEG6:
        F = pools.pool_rate(leg_rates, leg6, "flexor")
        E = pools.pool_rate(leg_rates, leg6, "extensor")
        d = OrderedDict()
        for w in W:
            d[f"F_{w.lower()}"] = window_mean(F, W[w])
            d[f"E_{w.lower()}"] = window_mean(E, W[w])
        out["pools"][leg6] = d
    n_vnc = max(1, int(rec.get("n_vnc", 1)))
    frac = np.asarray(rec["vnc_active"], dtype=np.float64) / n_vnc
    vr = np.asarray(rec["vnc_rate"], dtype=np.float64)
    out["vnc"] = OrderedDict([
        ("n", int(rec.get("n_vnc", 0))),
        ("rate_rest", window_mean(vr, W["REST"])), ("rate_ramp", window_mean(vr, W["RAMP"])),
        ("rate_hold", window_mean(vr, W["HOLD"])), ("rate_post", window_mean(vr, W["POST"])),
        ("active_frac_max_rest", float(frac[W["REST"][0]: W["REST"][1]].max())),
        ("active_frac_max_hold", float(frac[W["HOLD"][0]: W["HOLD"][1]].max())),
        ("active_max_hold", int(np.asarray(rec["vnc_active"])[W["HOLD"][0]: W["HOLD"][1]].max())),
        ("rate_max_step", float(vr.max())),
    ])
    out["leg_mn_active"] = int((leg_rates.max(axis=0) > 0).sum()) if leg_rates.size else 0
    out["leg_mn_rate_mean"] = float(leg_rates.mean()) if leg_rates.size else 0.0
    out["drive_cells_mean"] = float(np.mean(rec["drive_cells"]))
    out["driven_groups"] = list(rec.get("driven_groups", []))
    keys = list(rec.get("group_keys", []))
    pr = np.asarray(rec["proprio_rates"], dtype=np.float64)
    touch = np.asarray(rec["touch"], dtype=np.float64)
    leg6 = rec.get("leg")
    if leg6 is not None:
        li = LEG6.index(leg6)
        out["touch"] = OrderedDict(rest=window_mean(touch[:, li], W["REST"]), hold=window_mean(touch[:, li], W["HOLD"]))
        out["touch"]["change"] = out["touch"]["hold"] - out["touch"]["rest"]
        out["latency_ms"] = _latency_ms(pools.pool_rate(leg_rates, leg6, "flexor"), schedule)
        out["joints"] = OrderedDict()
        for joint, idx in pools.joints.get(leg6, {}).items():
            x = leg_rates[:, pools.positions(idx)].mean(axis=1)
            out["joints"][joint] = OrderedDict(n=int(len(idx)), hold_minus_rest=window_mean(x, W["HOLD"]) - window_mean(x, W["REST"]))
    if rec.get("direction") is not None and keys:
        exp = expected if expected is not None else expected_rates(schedule)
        ck, cl, hk = feco_keys(leg6)
        r0 = OrderedDict()

        def col(key):
            return pr[:, keys.index(key)] if key in keys else None

        claw, club, hook = col(ck), col(cl), col(hk)
        r0["claw_rest"] = window_mean(claw, W["REST"]) if claw is not None else None
        r0["claw_hold"] = window_mean(claw, W["HOLD"]) if claw is not None else None
        r0["clubhook_ramp"] = [window_mean(x, W["RAMP"]) if x is not None else None for x in (club, hook)]
        r0["clubhook_hold"] = [window_mean(x, W["HOLD"]) if x is not None else None for x in (club, hook)]
        r0["expected"] = OrderedDict(claw_rest=exp["claw_rest"], claw_hold=exp[f"claw_hold_{rec['direction']}"],
                                     clubhook_ramp=exp["clubhook_ramp"], clubhook_hold=0.0)
        own = set(feco_keys(leg6)) | {f"{leg6}/campaniform/contact"}
        others = [k for k in keys if k not in own]
        span = OrderedDict((k, float(pr[:, keys.index(k)].max() - pr[:, keys.index(k)].min())) for k in others)
        r0["others_max_span_hz"] = max(span.values()) if span else 0.0
        r0["others_varying"] = [k for k, s in span.items() if s > tol]
        r0["others_varying_span_hz"] = OrderedDict((k, span[k]) for k in r0["others_varying"])
        r0["others_varying_excluding_contact"] = [k for k in r0["others_varying"] if not k.endswith("/campaniform/contact")]
        camp = col(f"{leg6}/campaniform/contact")
        r0["campaniform_rest_hold"] = ([window_mean(camp, W["REST"]), window_mean(camp, W["HOLD"])] if camp is not None else None)
        driven = set(out["driven_groups"])
        arm = rec.get("arm")
        if arm == "LOCAL" or rec.get("label"):
            r0["others_undriven"] = driven <= own
        else:
            r0["others_undriven"] = None
        checks = [
            r0["claw_rest"] is not None and abs(r0["claw_rest"] - exp["claw_rest"]) <= tol,
            r0["claw_hold"] is not None and abs(r0["claw_hold"] - exp[f"claw_hold_{rec['direction']}"]) <= tol,
            all(x is not None and abs(x - exp["clubhook_ramp"]) <= tol for x in r0["clubhook_ramp"]),
            all(x is not None and abs(x) <= tol for x in r0["clubhook_hold"]),
            not r0["others_varying"],
            r0["others_undriven"] in (None, True),
        ]
        r0["checks"] = OrderedDict(zip(("claw_rest", "claw_hold", "clubhook_ramp", "clubhook_hold", "others_constant", "others_undriven"),
                                       [bool(c) for c in checks]))
        r0["passed"] = bool(all(checks))
        r0["passed_excluding_contact"] = bool(all(checks[:4]) and not r0["others_varying_excluding_contact"] and checks[5])
        out["R0"] = r0
    return out


# ---- statistics and metrics (pure functions of summaries) -----------------------------------------

def _sd(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def response(D, D0, se_multiple: float = SE_MULTIPLE) -> OrderedDict:
    """R = mean D - mean D0 with the two per-condition standard errors added in quadrature."""
    D = np.asarray(D, dtype=np.float64)
    D0 = np.asarray(D0, dtype=np.float64)
    if len(D) == 0 or len(D0) == 0:
        return OrderedDict(R=None, SE=None, n=int(len(D)), n0=int(len(D0)), D=[float(x) for x in D],
                           D0=[float(x) for x in D0], evaluable=False, reason="no trials")
    R = float(D.mean() - D0.mean())
    se = float(np.sqrt(_sd(D) ** 2 / len(D) + _sd(D0) ** 2 / len(D0))) if len(D) > 1 and len(D0) > 1 else float("nan")
    return OrderedDict(R=R, SE=se, n=int(len(D)), n0=int(len(D0)), mean_D=float(D.mean()), mean_D0=float(D0.mean()),
                       D=[float(x) for x in D], D0=[float(x) for x in D0],
                       evaluable=bool(np.isfinite(se)), reason="" if np.isfinite(se) else "fewer than 2 seeds",
                       se_multiple=se_multiple)


def passes_sign(stat: dict, direction: str, se_multiple: float = SE_MULTIPLE) -> bool:
    """EXT passes when R > +2 SE; FLEX when R < -2 SE."""
    if not stat.get("evaluable"):
        return False
    R, se = stat["R"], stat["SE"]
    return bool(R > se_multiple * se) if direction == "EXT" else bool(R < -se_multiple * se)


def table_of(summaries: list) -> OrderedDict:
    """(condition, leg, direction, seed, label) -> summary."""
    t = OrderedDict()
    for s in summaries:
        t[(s["condition"], s.get("leg"), s.get("direction"), int(s["seed"]), s.get("label") or "")] = s
    return t


def silent_for(table: dict, condition: str, leg6: str | None, seed: int, label: str = ""):
    """The matching silent trial: the leg's own (LOCAL, R5) else the arm's one (STANDING)."""
    scond = "SILENT-SCRAMBLED" if "SCRAMBLED" in condition else "SILENT"
    return table.get((scond, leg6, None, seed, label)) or table.get((scond, None, None, seed, label))


def case_stat(table: dict, condition: str, leg6: str, direction: str, seeds, pool_leg: str, label: str = "") -> OrderedDict:
    """D and D0 over seeds for the pools of `pool_leg` in the trials that perturbed `leg6`."""
    D, D0, Fp, Ep, used = [], [], [], [], []
    for s in seeds:
        t = table.get((condition, leg6, direction, int(s), label))
        t0 = silent_for(table, condition, leg6, int(s), label)
        if t is None or t0 is None:
            continue
        p, p0 = t["pools"][pool_leg], t0["pools"][pool_leg]
        D.append((p["F_hold"] - p["E_hold"]) - (p["F_rest"] - p["E_rest"]))
        D0.append((p0["F_hold"] - p0["E_hold"]) - (p0["F_rest"] - p0["E_rest"]))
        Fp.append((p["F_hold"] - p["F_rest"]) - (p0["F_hold"] - p0["F_rest"]))
        Ep.append((p["E_hold"] - p["E_rest"]) - (p0["E_hold"] - p0["E_rest"]))
        used.append(int(s))
    st = response(D, D0)
    st["seeds"] = used
    st["flexor_part"] = float(np.mean(Fp)) if Fp else None
    st["extensor_part"] = float(np.mean(Ep)) if Ep else None
    st["pool_leg"] = pool_leg
    return st


def r1_sign(table: dict, condition: str, seeds, legs=LEGS_TESTED, directions=DIRECTIONS) -> OrderedDict:
    """R1 on one condition (REAL for R1 proper, SCRAMBLED for R3): per (leg, direction) R, SE, parts, contralateral."""
    per = OrderedDict()
    for leg in legs:
        for d in directions:
            st = case_stat(table, condition, leg, d, seeds, leg)
            st["passed"] = passes_sign(st, d)
            st["contralateral"] = case_stat(table, condition, leg, d, seeds, contra(leg))
            per[f"{leg}/{d}"] = st
    out = OrderedDict(condition=condition, per_case=per)
    for d in directions:
        out[f"{d}_legs_passing"] = [leg for leg in legs if per[f"{leg}/{d}"]["passed"]]
        out[f"{d}_passed"] = len(out[f"{d}_legs_passing"]) >= R1_MIN_LEGS
    out["required_legs"] = R1_MIN_LEGS
    out["n_evaluable"] = int(sum(1 for x in per.values() if x.get("evaluable")))
    out["n_with_data"] = int(sum(1 for x in per.values() if x.get("n", 0) > 0))
    return out


def r2_locality(r1: dict, se_multiple: float = SE_MULTIPLE) -> OrderedDict:
    """|R_L| - |R_L'| > 2 sqrt(SE_L^2 + SE_L'^2) on every case that passed R1; undefined when none did."""
    per = OrderedDict()
    for key, st in r1["per_case"].items():
        if not st["passed"]:
            continue
        c = st["contralateral"]
        ok = c.get("evaluable") and st.get("evaluable")
        margin = (abs(st["R"]) - abs(c["R"])) if ok else None
        thr = se_multiple * math.sqrt(st["SE"] ** 2 + c["SE"] ** 2) if ok else None
        per[key] = OrderedDict(R=st["R"], R_contra=c["R"], SE=st["SE"], SE_contra=c["SE"], margin=margin,
                               threshold=thr, passed=bool(ok and margin > thr))
    if not per:
        return OrderedDict(passed=False, defined=False, reason="no case passed R1, so R2 is undefined", per_case=per)
    return OrderedDict(passed=bool(all(x["passed"] for x in per.values())), defined=True,
                       cases_passing=[k for k, x in per.items() if x["passed"]], per_case=per)


def r3_control(r1_scrambled: dict, max_passing: int = R3_MAX_SCRAMBLED_PASSING) -> OrderedDict:
    """The R1 test on SCRAMBLED passes on at most `max_passing` of the 6 cases."""
    per = r1_scrambled["per_case"]
    passing = [k for k, x in per.items() if x["passed"]]
    n_eval = sum(1 for x in per.values() if x.get("evaluable"))
    return OrderedDict(passed=bool(n_eval > 0 and len(passing) <= max_passing), scrambled_cases_passing=passing,
                       n_passing=len(passing), n_cases=len(per), n_evaluable=int(n_eval), max_passing=max_passing,
                       reason="" if n_eval else "no evaluable SCRAMBLED case")


def r4_ignition(summaries: list, active_fraction: float = R4_ACTIVE_FRACTION, multiple: float = R4_RATE_MULTIPLE,
                offset: float = R4_RATE_OFFSET_HZ) -> OrderedDict:
    """
    In every REAL and SILENT trial: (a) the VNC active fraction in every HOLD step is below
    0.10 and (b) the HOLD mean rate is below 4 x the REST rate + 0.5 Hz. The tonic clause:
    no SILENT trial has a REST step with the active fraction at or above 0.10. SCRAMBLED
    is reported the same way and never gates.
    """
    rows = OrderedDict()
    for s in summaries:
        v = s["vnc"]
        a = v["active_frac_max_hold"] < active_fraction
        b = v["rate_hold"] < multiple * v["rate_rest"] + offset
        key = "/".join([s["condition"], s.get("leg") or "-", s.get("direction") or "-", str(s["seed"]), s.get("label") or ""]).rstrip("/")
        rows[key] = OrderedDict(condition=s["condition"], active_frac_max_hold=v["active_frac_max_hold"],
                                active_frac_max_rest=v["active_frac_max_rest"], rate_rest=v["rate_rest"],
                                rate_hold=v["rate_hold"], a=bool(a), b=bool(b), passed=bool(a and b))
    real = [r for r in rows.values() if "SCRAMBLED" not in r["condition"]]
    scr = [r for r in rows.values() if "SCRAMBLED" in r["condition"]]
    silent = [r for r in real if r["condition"] == "SILENT"]
    tonic_ok = all(r["active_frac_max_rest"] < active_fraction for r in silent)
    return OrderedDict(
        passed=bool(real and all(r["passed"] for r in real)), tonic_ok=bool(tonic_ok),
        n_real=len(real), n_real_failing=sum(not r["passed"] for r in real),
        max_active_frac_hold_real=max((r["active_frac_max_hold"] for r in real), default=None),
        max_active_frac_rest_silent=max((r["active_frac_max_rest"] for r in silent), default=None),
        scrambled_passed=bool(scr and all(r["passed"] for r in scr)) if scr else None,
        max_active_frac_hold_scrambled=max((r["active_frac_max_hold"] for r in scr), default=None),
        rows=rows)


def verdict_of(r1: dict, r2: dict, r3: dict, r4: dict) -> OrderedDict:
    """The named outcomes in the protocol's order."""
    ext, flex = r1["EXT_passed"], r1["FLEX_passed"]
    if r1.get("n_with_data", r1["n_evaluable"]) == 0:
        v, why = "NOT RUN", "no REAL case has a trial"
    elif not r4["tonic_ok"]:
        v, why = "NOT EVALUABLE", "tonic ignition: a SILENT trial had >= 10 % of the VNC active in a REST step"
    elif not r4["passed"]:
        v, why = "NOT EVALUABLE", "ignition under the perturbation: R4 failed on a REAL or SILENT trial"
    elif ext and flex and r2["passed"] and r3["passed"]:
        v, why = "PASS", "R1 both directions on >= 2 of 3 legs, R2, R3, R4"
    elif ext and r2["passed"] and r3["passed"] and not flex:
        v, why = "ONE-SIDED", f"R1-EXT on {len(r1['EXT_legs_passing'])} legs, R2, R3, R4; R1-FLEX on {len(r1['FLEX_legs_passing'])} legs"
    else:
        parts = []
        if not ext:
            parts.append(f"R1-EXT on {len(r1['EXT_legs_passing'])} of 3 legs")
        if not flex:
            parts.append(f"R1-FLEX on {len(r1['FLEX_legs_passing'])} of 3 legs")
        if ext and not r2["passed"]:
            parts.append("R2 " + ("undefined" if not r2.get("defined") else "failed"))
        if not r3["passed"]:
            parts.append(f"R3 failed (scramble passes {r3['n_passing']} of {r3['n_cases']})")
        v, why = "FAIL", "; ".join(parts) or "the PASS rule did not hold"
    return OrderedDict(verdict=v, why=why, R1_EXT=bool(ext), R1_FLEX=bool(flex), R2=bool(r2["passed"]),
                       R3=bool(r3["passed"]), R4=bool(r4["passed"]), R4_tonic=bool(r4["tonic_ok"]))


def evaluate_arm(summaries: list, seeds=None, legs=LEGS_TESTED, directions=DIRECTIONS) -> OrderedDict:
    """R0-R4 and the verdict of one arm from its trial summaries (a pure function; the tests feed it synthetic ones)."""
    table = table_of(summaries)
    if seeds is None:
        seeds = sorted({int(s["seed"]) for s in summaries})
    r0_rows = OrderedDict((k, s["R0"]) for k, s in ((f"{s['condition']}/{s['leg']}/{s['direction']}/{s['seed']}", s)
                                                   for s in summaries if "R0" in s))
    r0 = OrderedDict(passed=bool(r0_rows) and all(x["passed"] for x in r0_rows.values()), n=len(r0_rows),
                     passed_excluding_contact=bool(r0_rows) and all(x.get("passed_excluding_contact", x["passed"]) for x in r0_rows.values()),
                     failing=[k for k, x in r0_rows.items() if not x["passed"]],
                     failing_excluding_contact=[k for k, x in r0_rows.items() if not x.get("passed_excluding_contact", x["passed"])],
                     note="the protocol says R0 must hold or the run is void; both readings are written (deviations, 2026-09-13) and the verdict below is the metrics' verdict either way",
                     touch_change=OrderedDict((k, s["touch"]["change"]) for k, s in
                                              ((f"{s['condition']}/{s['leg']}/{s['direction']}/{s['seed']}", s)
                                               for s in summaries if s.get("touch") and s.get("direction"))),
                     rows=r0_rows)
    r1 = r1_sign(table, "REAL", seeds, legs, directions)
    r2 = r2_locality(r1)
    r1s = r1_sign(table, "SCRAMBLED", seeds, legs, directions)
    r3 = r3_control(r1s)
    r4 = r4_ignition(summaries)
    vd = verdict_of(r1, r2, r3, r4)
    reported = OrderedDict()
    for leg in legs:
        for d in directions:
            lat = [s.get("latency_ms") for s in summaries if s["condition"] == "REAL" and s.get("leg") == leg and s.get("direction") == d and not s.get("label")]
            joints = OrderedDict()
            for s in summaries:
                if s["condition"] == "REAL" and s.get("leg") == leg and s.get("direction") == d and not s.get("label"):
                    for j, x in (s.get("joints") or {}).items():
                        joints.setdefault(j, []).append(x["hold_minus_rest"])
            post = [s["pools"][leg]["F_post"] - s["pools"][leg]["F_rest"] for s in summaries
                    if s["condition"] == "REAL" and s.get("leg") == leg and s.get("direction") == d and not s.get("label")]
            reported[f"{leg}/{d}"] = OrderedDict(
                latency_ms=lat, joints_hold_minus_rest_mean=OrderedDict((j, float(np.mean(v))) for j, v in joints.items()),
                flexor_post_minus_rest_mean=float(np.mean(post)) if post else None)
    active = OrderedDict()
    for c in CONDITIONS:
        xs = [s["leg_mn_active"] for s in summaries if s["condition"] == c and not s.get("label")]
        if xs:
            active[c] = OrderedDict(mean=float(np.mean(xs)), min=int(min(xs)), max=int(max(xs)))
    return OrderedDict(verdict=vd["verdict"], why=vd["why"], flags=vd,
                       void_under_strict_R0=bool(r0["n"] and not r0["passed"]),
                       void_under_R0_excluding_contact=bool(r0["n"] and not r0["passed_excluding_contact"]),
                       R0=r0, R1=r1, R2=r2, R3=r3, R4=r4,
                       R1_scrambled=r1s, reported=reported, leg_mn_active=active, seeds=list(seeds),
                       legs=list(legs), n_trials=len(summaries),
                       n_by_condition=OrderedDict((c, sum(1 for s in summaries if s["condition"] == c)) for c in CONDITIONS))


def evaluate_r5(summaries: list, seeds=None, legs=R5_LEGS) -> OrderedDict:
    """R and SE per sub-population and leg, EXT, REAL wiring; the predictions are written next to them; never gating."""
    table = table_of(summaries)
    if seeds is None:
        seeds = sorted({int(s["seed"]) for s in summaries})
    per = OrderedDict()
    for leg in legs:
        for label in R5_GROUPS:
            st = case_stat(table, "REAL", leg, "EXT", seeds, leg, label)
            n_cells = [s["drive_cells_mean"] for s in summaries if s.get("label") == label and s.get("leg") == leg and s["condition"] == "REAL"]
            st["cells"] = float(np.mean(n_cells)) if n_cells else 0.0
            st["sign"] = None if st.get("R") is None else (1 if st["R"] > 0 else -1 if st["R"] < 0 else 0)
            st["beyond_2se"] = bool(st.get("evaluable") and abs(st["R"]) > SE_MULTIPLE * st["SE"])
            per[f"{leg}/{label}"] = st
    out = OrderedDict(gating=False, per_group=per, seeds=list(seeds), n_trials=len(summaries))
    out["predictions"] = OrderedDict(
        club="smallest |R| (Lee 2025: club axons make no direct motor synapses)",
        claw_codes="opposite signs if SNpp50 / SNpp51 are the flexion / extension sub-populations",
        hook_codes="opposite signs if SNpp39 / SNpp41 are")
    for leg in legs:
        Rs = {label: per[f"{leg}/{label}"].get("R") for label in R5_GROUPS}
        if all(v is not None for v in Rs.values()):
            out[f"{leg}_club_smallest"] = bool(abs(Rs["club_all"]) <= min(abs(v) for k, v in Rs.items() if k != "club_all"))
            out[f"{leg}_claw_codes_opposite"] = bool(Rs["claw_SNpp50"] * Rs["claw_SNpp51"] < 0)
            out[f"{leg}_hook_codes_opposite"] = bool(Rs["hook_SNpp39"] * Rs["hook_SNpp41"] < 0)
    return out


# ---- the result document ----------------------------------------------------------------------------

def summarise(arms: dict, r5=None, closed=None, provenance=None, schedule: Schedule = DEFAULT_SCHEDULE,
              seeds=None, legs=LEGS_TESTED, not_run=None, quick: bool = False) -> OrderedDict:
    """
    build/reflex_openloop.json from {arm: [trial summaries]}: every arm's R0-R4 and
    verdict, R5, the closed loop (or why it was not run), the constants, the protocol's md5.
    The protocol's verdict is the STANDING arm's; LOCAL and V2 carry their own names.
    """
    res = OrderedDict()
    res["stage"] = "reflex (cord/PROTOCOL_REFLEX.md)"
    res["question"] = ("when one knee of the standing fly is displaced and the committed encoding drives that leg's FeCO, "
                       "do that leg's knee pools answer with the resisting sign, locally, on the measured wiring and not "
                       "on its scramble, without the cord igniting?")
    res["quick"] = bool(quick)
    if quick:
        res["note"] = "a --quick smoke of the apparatus (fewer seeds, legs and arms); not a result of the protocol"
    res["protocol"] = OrderedDict(path=str(PROTOCOL), md5=protocol_md5())
    ev = OrderedDict()
    for arm, summaries in arms.items():
        ev[arm] = evaluate_arm(summaries, seeds=seeds, legs=legs)
        ev[arm]["name"] = f"{ev[arm]['verdict']}-{arm}" if arm != "STANDING" else ev[arm]["verdict"]
    for arm, why in (not_run or {}).items():
        ev.setdefault(arm, OrderedDict(verdict="NOT RUN", why=why, name=f"NOT RUN-{arm}"))
    res["verdict"] = ev["STANDING"]["verdict"] if "STANDING" in ev else "NOT RUN"
    res["verdict_why"] = ev["STANDING"]["why"] if "STANDING" in ev else "the STANDING arm was not run"
    res["verdict_note"] = "the protocol's verdict is the STANDING arm's; LOCAL and V2 are reported under their own names and never promote it"
    if res["verdict"] == "NOT EVALUABLE" and ev.get("LOCAL", {}).get("verdict") not in (None, "NOT EVALUABLE", "NOT RUN"):
        res["verdict_note"] += f"; STANDING is NOT EVALUABLE and LOCAL is not, so LOCAL's verdict ({ev['LOCAL']['name']}) is the one reported to the README under its own name"
    res["arms"] = ev
    res["R5"] = evaluate_r5(r5, seeds=seeds) if r5 else OrderedDict(gating=False, run=False, reason="not run")
    res["closed_loop"] = closed if closed is not None else OrderedDict(run=False, reason="not run")
    res["constants"] = CONSTANTS
    res["schedule"] = schedule.to_json()
    res["expected_rates"] = expected_rates(schedule)
    res["provenance"] = provenance or OrderedDict()
    res["deviations"] = DEVIATIONS
    res["n_trials"] = int(sum(len(s) for s in arms.values()) + (len(r5) if r5 else 0))
    return res


def write_result(res: dict, path: Path = RESULT_OPEN) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=_json_default), encoding="utf-8")
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    raise TypeError(f"not JSON: {type(o).__name__}")


# ---- the open-loop figure ---------------------------------------------------------------------------

def figure_open(recs: list, res: dict, pools: Pools, path: Path = FIGURE, arm: str = "STANDING",
                schedule: Schedule = DEFAULT_SCHEDULE, legs=LEGS_TESTED, also: Path | None = FIGURE_OPEN) -> Path:
    """One row per leg, EXT and FLEX columns: the perturbed leg's flexor and extensor pool rates (mean over seeds), REAL solid vs SCRAMBLED dashed, SILENT dotted; the ramp, hold and return shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = schedule.n_steps
    t = (np.arange(n) + 0.5) * schedule.dt_s * 1000.0
    k0, k1, k2, k3 = schedule.marks
    fig, axes = plt.subplots(len(legs), 2, figsize=(13, 3.2 * len(legs)), squeeze=False, sharex=True)
    ev = res.get("arms", {}).get(arm, {})
    for i, leg in enumerate(legs):
        for j, d in enumerate(DIRECTIONS):
            ax = axes[i, j]
            for cond, ls in (("REAL", "-"), ("SCRAMBLED", "--")):
                rs = [r for r in recs if r["condition"] == cond and r["leg"] == leg and r["direction"] == d and not r.get("label")]
                if not rs:
                    continue
                F = np.mean([pools.pool_rate(r["leg_rates"], leg, "flexor") for r in rs], axis=0)
                E = np.mean([pools.pool_rate(r["leg_rates"], leg, "extensor") for r in rs], axis=0)
                ax.plot(t, F, ls=ls, color="tab:blue", lw=1.3, label=f"{cond} flexor")
                ax.plot(t, E, ls=ls, color="tab:red", lw=1.3, label=f"{cond} extensor")
            sil = [r for r in recs if r["condition"] == "SILENT" and (r["leg"] in (None, leg)) and not r.get("label")]
            if sil:
                F0 = np.mean([pools.pool_rate(r["leg_rates"], leg, "flexor") for r in sil], axis=0)
                ax.plot(t, F0, ls=":", color="tab:blue", lw=1.0, label="SILENT flexor")
            for a, b, col in ((k0, k1, "tab:orange"), (k1, k2, "tab:green"), (k2, k3, "tab:orange")):
                ax.axvspan(a * schedule.dt_s * 1000, b * schedule.dt_s * 1000, color=col, alpha=0.10)
            st = ev.get("R1", {}).get("per_case", {}).get(f"{leg}/{d}")
            title = f"{leg} {d}"
            if st and st.get("R") is not None:
                se = st["SE"] if st["SE"] is not None and np.isfinite(st["SE"]) else float("nan")
                title += f": R = {st['R']:+.2f} Hz, SE {se:.2f}, R1 {'pass' if st['passed'] else 'fail'}"
            ax.set_title(title, fontsize=10)
            ax.set_ylabel("Hz per motor neuron")
            if i == len(legs) - 1:
                ax.set_xlabel("ms (rest, ramp, hold, return, rest)")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, ncol=3)
    v = res.get("arms", {}).get(arm, {})
    r4 = v.get("R4", {})
    fig.suptitle(f"therealfly reflex, {arm} arm: {v.get('name', v.get('verdict', '?'))} ({v.get('why', '')}); "
                 f"R4 max VNC active fraction in HOLD {r4.get('max_active_frac_hold_real')}", fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    if also is not None:
        fig.savefig(Path(also), dpi=110)
    plt.close(fig)
    return path


# ---- the closed loop --------------------------------------------------------------------------------

def open_closed_body(leg6: str):
    """
    MujocoBody in position mode (the 47 other leg actuators are flybody's stock servos
    holding the keyframe) with the perturbed knee's actuator alone switched to force mode
    in place, exactly as MujocoBody.__init__ does for all 48 in force mode, and joints()
    rebuilt so the coupling sees ctrl in [-1, 1] and rest 0 on that knee.
    """
    from body.mujoco_body import FORCE_CTRL_RANGE, MujocoBody

    class KneeFreeBody(MujocoBody):
        def __init__(self, actuator: str):
            super().__init__(mode="position")
            import mujoco
            m = self.model
            i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator)
            if i < 0:
                raise KeyError(f"no actuator named {actuator!r}")
            m.actuator_biasprm[i, :] = 0.0
            m.actuator_ctrlrange[i] = FORCE_CTRL_RANGE
            m.actuator_ctrllimited[i] = 1
            self.free_actuator = actuator
            self.free_index = int(i)
            self._joints = self._build_joints()
            self.reset()

        def describe(self):
            d = super().describe()
            d["free_knee"] = OrderedDict(actuator=self.free_actuator, mode="force (biasprm 0, ctrl in [-1, 1]); the 47 others are the stock servos at their keyframe angle")
            return d

    return KneeFreeBody(knee_joint(leg6))


def open_closed_coupling(body):
    """body.coupling.Coupling on the stage-0 map, this body's joints and the measured signs (K = 1, the committed constants)."""
    from body import coupling as cp
    from body import signs as sg
    joints = list(body.joints())
    loaded = sg.load_signs()
    have = {j["actuator"] for j in joints}
    signs = OrderedDict((a, s) for a, s in loaded.items() if a in have)
    return cp.Coupling(cp.MotorMap.load(), joints, K=cp.K_DEFAULT, signs=signs, signs_source=str(sg.SIGN_MAP_PATH))


def _actuator_force(body, actuator: str) -> float:
    try:
        import mujoco
        i = mujoco.mj_name2id(body.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator)
        return float(body.data.actuator_force[i]) if i >= 0 else float("nan")
    except Exception:
        return float("nan")


def run_closed_trial(body, leg6: str, direction: str, amp: float, seed: int = 0, brain=None, coupling=None,
                     proprio=None, sel: tuple = (), pools: Pools | None = None, vnc_idx=None,
                     schedule: PulseSchedule = DEFAULT_PULSE, cord: bool = True) -> OrderedDict:
    """
    One closed-loop trial. CORD: per step the body's state drives the cord (50 LIF steps,
    state carried), the coupling turns the pools into ctrl, only the perturbed knee's ctrl
    is applied (cord + pulse); the other 43 mapped outputs are computed and recorded, not
    applied. PASSIVE (cord=False): the same body and pulse with the cord's ctrl at 0 and
    no brain stepped. A MuJoCo warning (strict body) ends the trial as not evaluable.
    """
    act = knee_joint(leg6)
    n = schedule.n_steps
    dt = schedule.dt_s
    body.reset()
    if cord:
        coupling.reset()
        lif = lif_steps_per_physics_step(brain, dt)
        record = OrderedDict(coupling.record())
        record["leg"] = np.asarray(pools.leg, dtype=np.int64)
        record["vnc"] = np.asarray(vnc_idx, dtype=np.int64)
    st = body.state()
    h0 = float(st.get("body_height", np.nan))
    rec = OrderedDict([
        ("condition", "CORD" if cord else "PASSIVE"), ("leg", leg6), ("direction", direction), ("seed", int(seed)),
        ("amp", float(amp)), ("time", (np.arange(n) + 1) * dt),
        ("q", np.full(n, np.nan)), ("qvel", np.full(n, np.nan)), ("ctrl_cord", np.zeros(n)), ("ctrl_pulse", np.zeros(n)),
        ("ctrl_applied", np.zeros(n)), ("force", np.full(n, np.nan)), ("body_height", np.full(n, np.nan)),
        ("body_pitch", np.full(n, np.nan)), ("body_roll", np.full(n, np.nan)), ("n_clipped", np.zeros(n, dtype=np.int64)),
        ("F", np.zeros(n)), ("E", np.zeros(n)), ("vnc_rate", np.zeros(n)), ("vnc_active", np.zeros(n, dtype=np.int64)),
        ("touch", np.zeros((n, 6))), ("wall_s", np.zeros(n)), ("initial_height", h0), ("error", ""), ("n_steps_done", 0),
    ])
    ctrl_names, ctrl_rows = [], []
    state = None
    sign = DIRECTION_SIGN[direction]
    for k in range(n):
        t0 = time.time()
        u = 0.0
        if cord:
            drive = drive_from(proprio.rates(st), sel)
            out = brain.run(drive, lif, record=record, seed=int(seed), state=state)
            state = out["_state"]
            ctrl = coupling.step(coupling.pool_rates(out), dt)
            u = float(ctrl.get(act, 0.0))
            if not ctrl_names:
                ctrl_names = [str(c) for c in ctrl]
            ctrl_rows.append([float(ctrl.get(c, 0.0)) for c in ctrl_names])
            if pools is not None:
                lr = np.asarray(out["leg"], dtype=np.float64)[None, :]
                rec["F"][k] = pools.pool_rate(lr, leg6, "flexor")[0]
                rec["E"][k] = pools.pool_rate(lr, leg6, "extensor")[0]
            v = np.asarray(out["vnc"], dtype=np.float64)
            rec["vnc_rate"][k] = float(v.mean()) if v.size else 0.0
            rec["vnc_active"][k] = int((v > 0).sum())
        pulse = sign * float(amp) if schedule.pulse_on(k) else 0.0
        rec["ctrl_cord"][k], rec["ctrl_pulse"][k], rec["ctrl_applied"][k] = u, pulse, u + pulse
        body.set_ctrl({act: u + pulse})
        try:
            body.step(dt)
        except RuntimeError as e:
            rec["error"] = str(e)
            break
        st = body.state()
        rec["q"][k] = float(st["joint_angles"][act])
        rec["qvel"][k] = float(st["joint_velocities"][act])
        rec["force"][k] = _actuator_force(body, act)
        rec["body_height"][k] = float(st.get("body_height", np.nan))
        rec["body_pitch"][k] = float(st.get("body_pitch", np.nan))
        rec["body_roll"][k] = float(st.get("body_roll", np.nan))
        rec["n_clipped"][k] = int(getattr(body, "n_clipped", 0))
        rec["touch"][k] = touch_vector(st)
        rec["wall_s"][k] = time.time() - t0
        rec["n_steps_done"] = k + 1
    rec["ctrl_names"] = ctrl_names
    rec["ctrl_all"] = np.asarray(ctrl_rows, dtype=np.float64) if ctrl_rows else np.zeros((0, 0))
    return rec


def closed_trial_metrics(rec: dict, schedule: PulseSchedule = DEFAULT_PULSE, target: float = CL_TARGET_RAD,
                         height_fraction: float = CL_HEIGHT_FRACTION) -> OrderedDict:
    """q_pre, the C1 displacement X, the peak, the fall below 25 % of it, the residual, C0's sign, C2's guards, C3's drift."""
    W = schedule.windows()
    q = np.asarray(rec["q"], dtype=np.float64)
    n_done = int(rec.get("n_steps_done", len(q)))
    pre = q[W["PRE"][0]: W["PRE"][1]]
    q_pre = float(np.nanmean(pre)) if len(pre) and np.any(np.isfinite(pre)) else float("nan")
    dev = np.abs(q - q_pre)
    p0 = schedule.pulse_steps[0]
    after = dev[p0:n_done] if n_done > p0 else np.zeros(0)
    peak = float(np.nanmax(after)) if after.size else float("nan")
    t_peak = round((p0 + int(np.nanargmax(after)) + 1) * schedule.dt_s, 6) if after.size else None
    below = None
    if after.size and np.isfinite(peak) and peak > 0:
        ip = int(np.nanargmax(after))
        later = np.flatnonzero(after[ip:] < CL_PEAK_FALL_FRACTION * peak)
        below = round((p0 + ip + later[0] + 1) * schedule.dt_s, 6) if len(later) else "never"
    X = dev[W["C1"][0]: W["C1"][1]]
    X = float(np.nanmean(X)) if len(X) and np.any(np.isfinite(X)) else float("nan")
    cc = np.asarray(rec["ctrl_cord"], dtype=np.float64)
    c0 = float(np.mean(cc[W["C0"][0]: W["C0"][1]]))
    pulse_sign = DIRECTION_SIGN[rec["direction"]]
    h = np.asarray(rec["body_height"], dtype=np.float64)[:n_done]
    h0 = float(rec.get("initial_height", np.nan))
    height_ok = bool(n_done == schedule.n_steps and np.isfinite(h0) and np.all(h >= height_fraction * h0))
    evaluable = bool(not rec.get("error") and height_ok and np.isfinite(X) and np.isfinite(q_pre))
    reason = rec.get("error") or ("" if height_ok else f"thorax height fell below {height_fraction:.0%} of its initial value") or ("" if evaluable else "no finite displacement")
    return OrderedDict(
        condition=rec["condition"], leg=rec["leg"], direction=rec["direction"], seed=int(rec["seed"]), amp=float(rec["amp"]),
        q_pre=q_pre, X=X, peak=peak, t_peak_s=t_peak, t_below_25pct_s=below,
        residual=float(dev[n_done - 1]) if n_done else float("nan"),
        c0_ctrl_cord_mean=c0, c0_opposes_pulse=bool(c0 * pulse_sign < 0),
        c3_drift_pre=q_pre - 0.0, c3_ctrl_cord_pre_mean=float(np.mean(cc[: schedule.pulse_steps[0]])),
        n_clipped=int(np.asarray(rec["n_clipped"])[n_done - 1]) if n_done else 0,
        height_min_fraction=float(np.nanmin(h) / h0) if len(h) and np.isfinite(h0) and h0 > 0 else None,
        evaluable=evaluable, reason=reason)


def c1_return(X_cord, X_passive, se_multiple: float = SE_MULTIPLE) -> OrderedDict:
    """mean_s X_CORD < X_PASSIVE by more than 2 SE; the PASSIVE SE (expected 0) is added in quadrature."""
    a = np.asarray(X_cord, dtype=np.float64)
    b = np.asarray(X_passive, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return OrderedDict(passed=False, evaluable=False, reason="no trials", n_cord=int(len(a)), n_passive=int(len(b)))
    se_a = _sd(a) / math.sqrt(len(a)) if len(a) > 1 else float("nan")
    se_b = (_sd(b) / math.sqrt(len(b))) if len(b) > 1 else 0.0
    se = float(np.sqrt(se_a ** 2 + se_b ** 2)) if np.isfinite(se_a) else float("nan")
    diff = float(b.mean() - a.mean())
    return OrderedDict(passed=bool(np.isfinite(se) and diff > se_multiple * se), evaluable=bool(np.isfinite(se)),
                       X_cord_mean=float(a.mean()), X_passive_mean=float(b.mean()), difference=diff, SE=se,
                       X_cord=[float(x) for x in a], X_passive=[float(x) for x in b],
                       passive_sd=float(_sd(b)) if len(b) > 1 else None, n_cord=int(len(a)), n_passive=int(len(b)),
                       reason="" if np.isfinite(se) else "fewer than 2 CORD seeds")


def pulse_amplitude(table: list, target: float = CL_TARGET_RAD, min_reach: float = CL_MIN_REACH_RAD) -> OrderedDict:
    """
    From the passive ladder [(amp, peak displacement)], the amplitude whose peak is
    closest to the target; not evaluable if no rung reaches `min_reach`. A calibration of
    the pulse on the body, done before any cord run and applied to CORD and PASSIVE alike.
    """
    rows = [(float(a), float(p)) for a, p in table]
    reach = [r for r in rows if np.isfinite(r[1]) and r[1] >= min_reach]
    if not reach:
        return OrderedDict(evaluable=False, amp=None, reason=f"no ladder value moved the knee {min_reach} rad", table=rows)
    a, p = min(reach, key=lambda r: abs(r[1] - target))
    return OrderedDict(evaluable=True, amp=a, peak=p, target=target, table=rows)


def calibrate_pulse(body, leg6: str, direction: str, ladder=CL_LADDER, target: float = CL_TARGET_RAD,
                    min_reach: float = CL_MIN_REACH_RAD, schedule: PulseSchedule = CALIBRATION_PULSE) -> OrderedDict:
    """The passive ladder on the body: every rung, the peak displacement, the chosen amplitude."""
    table = []
    for a in ladder:
        rec = run_closed_trial(body, leg6, direction, a, seed=0, schedule=schedule, cord=False)
        m = closed_trial_metrics(rec, schedule)
        table.append((a, m["peak"] if not rec.get("error") else float("nan")))
    out = pulse_amplitude(table, target, min_reach)
    out["leg"], out["direction"] = leg6, direction
    return out


def closed_loop_verdict(metrics: list, one_sided: bool = False, legs=LEGS_TESTED, min_legs: int = CL_MIN_LEGS) -> OrderedDict:
    """C0-C3 per (leg, direction) from the trial metrics; CLOSED-LOOP PASS = C1 on >= 2 of 3 legs for both directions (EXT only under ONE-SIDED)."""
    directions = ("EXT",) if one_sided else DIRECTIONS
    per = OrderedDict()
    for leg in legs:
        for d in directions:
            cord = [m for m in metrics if m["leg"] == leg and m["direction"] == d and m["condition"] == "CORD"]
            pas = [m for m in metrics if m["leg"] == leg and m["direction"] == d and m["condition"] == "PASSIVE"]
            ev_c = [m for m in cord if m["evaluable"]]
            ev_p = [m for m in pas if m["evaluable"]]
            c2 = bool(cord and pas and len(ev_c) == len(cord) and len(ev_p) == len(pas))
            c1 = c1_return([m["X"] for m in ev_c], [m["X"] for m in ev_p])
            c1["passed"] = bool(c1["passed"] and c2)
            per[f"{leg}/{d}"] = OrderedDict(
                C1=c1, C2=OrderedDict(passed=c2, not_evaluable=[m["reason"] for m in cord + pas if not m["evaluable"]]),
                C0=OrderedDict(cord_ctrl_c0_mean=[m["c0_ctrl_cord_mean"] for m in cord],
                               opposes_pulse=[m["c0_opposes_pulse"] for m in cord],
                               passed=bool(cord and all(m["c0_opposes_pulse"] for m in cord))),
                C3=OrderedDict(drift_pre_cord=[m["c3_drift_pre"] for m in cord], drift_pre_passive=[m["c3_drift_pre"] for m in pas],
                               ctrl_cord_pre_mean=[m["c3_ctrl_cord_pre_mean"] for m in cord]),
                peak_cord=[m["peak"] for m in cord], peak_passive=[m["peak"] for m in pas],
                t_below_25pct_cord=[m["t_below_25pct_s"] for m in cord], t_below_25pct_passive=[m["t_below_25pct_s"] for m in pas],
                residual_cord=[m["residual"] for m in cord], residual_passive=[m["residual"] for m in pas],
                amp=(cord or pas)[0]["amp"] if (cord or pas) else None)
    out = OrderedDict(per_case=per, one_sided=bool(one_sided), directions=list(directions), min_legs=min_legs)
    for d in directions:
        out[f"{d}_legs_passing"] = [leg for leg in legs if per[f"{leg}/{d}"]["C1"]["passed"]]
    out["passed"] = bool(all(len(out[f"{d}_legs_passing"]) >= min_legs for d in directions))
    out["verdict"] = "CLOSED-LOOP PASS" if out["passed"] else "CLOSED-LOOP FAIL"
    out["rule"] = f"C1 on >= {min_legs} of 3 legs for {'EXT only (ONE-SIDED open loop)' if one_sided else 'both directions'}"
    return out


def run_closed_loop(brain, proprio, pools: Pools, vnc_idx, open_verdict: str, drive_arm: str = "STANDING",
                    seeds=SEEDS, legs=LEGS_TESTED, build_dir: Path = BUILD, verbose: bool = True, log=None,
                    prefix: str = "reflex_closedloop") -> OrderedDict:
    """
    Section 10: gated on the open-loop verdict (PASS: both directions; ONE-SIDED: EXT only;
    anything else: not run). Per leg and direction: the passive ladder calibrates the pulse,
    then 6 CORD seeds and 6 PASSIVE trials; C0-C3 and the closed-loop verdict.
    """
    say = log or print
    if open_verdict not in ("PASS", "ONE-SIDED"):
        return OrderedDict(run=False, reason=f"open-loop verdict {open_verdict}: the closed loop runs only after PASS or ONE-SIDED")
    one_sided = open_verdict == "ONE-SIDED"
    directions = ("EXT",) if one_sided else DIRECTIONS
    metrics, recs, calibration = [], [], OrderedDict()
    body_desc = coupling_desc = None
    t_start = time.time()
    for leg in legs:
        body = open_closed_body(leg)
        coupling = open_closed_coupling(body)
        body_desc, coupling_desc = _describe(body), _describe(coupling)
        sel = selection(proprio, drive_arm, leg)
        try:
            for d in directions:
                cal = calibrate_pulse(body, leg, d)
                calibration[f"{leg}/{d}"] = cal
                say(f"closed loop {leg} {d}: ladder {[(a, None if not np.isfinite(p) else round(p, 3)) for a, p in cal['table']]} -> amp {cal['amp']}")
                if not cal["evaluable"]:
                    continue
                amp = cal["amp"]
                for seed in seeds:
                    rec = run_closed_trial(body, leg, d, amp, seed=seed, brain=brain, coupling=coupling, proprio=proprio,
                                           sel=sel, pools=pools, vnc_idx=vnc_idx, cord=True)
                    m = closed_trial_metrics(rec)
                    metrics.append(m)
                    recs.append(rec)
                    say(f"  CORD {leg} {d} seed {seed}: X {m['X']:.4f} rad, peak {m['peak']:.4f}, c0 ctrl {m['c0_ctrl_cord_mean']:+.4f}, "
                        f"evaluable {m['evaluable']} {m['reason']}, {rec['wall_s'].sum():.1f} s")
                for seed in seeds:
                    rec = run_closed_trial(body, leg, d, amp, seed=seed, cord=False)
                    m = closed_trial_metrics(rec)
                    metrics.append(m)
                    recs.append(rec)
                say(f"  PASSIVE {leg} {d}: X {[round(m['X'], 4) for m in metrics if m['leg'] == leg and m['direction'] == d and m['condition'] == 'PASSIVE']}")
        finally:
            body.close()
    v = closed_loop_verdict(metrics, one_sided=one_sided, legs=legs)
    res = OrderedDict(run=True, open_loop_verdict=open_verdict, drive_arm=drive_arm, verdict=v["verdict"], passed=v["passed"],
                      rule=v["rule"], verdicts=v, calibration=calibration, metrics=metrics,
                      pulse_schedule=DEFAULT_PULSE.to_json(), calibration_schedule=CALIBRATION_PULSE.to_json(),
                      body=body_desc, coupling=coupling_desc, seconds=round(time.time() - t_start, 1),
                      predicted="a flexor-pool rise of dF Hz gives ctrl = -dF / 450 and torque 0.4 dF / 450 dyn cm (0.044 dyn cm at 50 Hz) "
                                "against a knee spring of 0.01 dyn cm/rad and a standing load of order 0.02 dyn cm")
    path = Path(build_dir) / f"{prefix}.npz"
    save_closed_npz(recs, path)
    res["npz"] = str(path)
    return res


def save_closed_npz(recs: list, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = OrderedDict()
    table = []
    fields = ("time", "q", "qvel", "ctrl_cord", "ctrl_pulse", "ctrl_applied", "force", "body_height", "body_pitch",
              "body_roll", "n_clipped", "F", "E", "vnc_rate", "vnc_active", "touch", "wall_s", "ctrl_all")
    for i, r in enumerate(recs):
        for f in fields:
            arrays[f"t{i}__{f}"] = np.asarray(r[f])
        table.append(OrderedDict((k, r.get(k)) for k in ("condition", "leg", "direction", "seed", "amp", "initial_height",
                                                          "error", "n_steps_done", "ctrl_names")))
    arrays["trials_json"] = np.array(json.dumps(table))
    arrays["pulse_schedule_json"] = np.array(json.dumps(DEFAULT_PULSE.to_json()))
    np.savez_compressed(path, **arrays)
    return path


def load_closed_npz(path: Path) -> list:
    recs = []
    with np.load(Path(path), allow_pickle=False) as z:
        table = json.loads(str(z["trials_json"]))
        for i, meta in enumerate(table):
            r = OrderedDict(meta)
            for k in z.files:
                if k.startswith(f"t{i}__"):
                    r[k.split("__", 1)[1]] = z[k]
            recs.append(r)
    return recs


def figure_closed(recs: list, res: dict, path: Path = FIGURE_CLOSED, legs=LEGS_TESTED) -> Path:
    """One row per leg: the knee angle over time, CORD seeds (thin) vs PASSIVE (thick black), the pulse shaded; the cord's ctrl below."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directions = res.get("verdicts", {}).get("directions", list(DIRECTIONS))
    fig, axes = plt.subplots(len(legs), len(directions), figsize=(6.5 * len(directions), 3.2 * len(legs)), squeeze=False, sharex=True)
    k0, k1 = DEFAULT_PULSE.pulse_steps
    for i, leg in enumerate(legs):
        for j, d in enumerate(directions):
            ax = axes[i, j]
            for r in recs:
                if r["leg"] != leg or r["direction"] != d:
                    continue
                t = np.asarray(r["time"]) * 1000.0
                if r["condition"] == "CORD":
                    ax.plot(t, r["q"], lw=0.8, color="tab:blue", alpha=0.7)
                    ax.plot(t, r["ctrl_cord"], lw=0.6, color="tab:green", alpha=0.6)
                else:
                    ax.plot(t, r["q"], lw=1.6, color="k")
            ax.axvspan(k0 * 10.0, k1 * 10.0, color="tab:orange", alpha=0.15)
            c = res.get("verdicts", {}).get("per_case", {}).get(f"{leg}/{d}", {}).get("C1", {})
            ax.set_title(f"{leg} {d}: C1 {'pass' if c.get('passed') else 'fail'} "
                         f"(X cord {c.get('X_cord_mean', float('nan')):.4f}, passive {c.get('X_passive_mean', float('nan')):.4f} rad)", fontsize=9)
            ax.set_ylabel("knee q (rad), cord ctrl (green)")
            if i == len(legs) - 1:
                ax.set_xlabel("ms")
    fig.suptitle(f"therealfly reflex, closed loop: {res.get('verdict')} ({res.get('rule', '')}); blue = CORD seeds, black = PASSIVE", fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---- the real pieces (never touched by the tests) --------------------------------------------------

class Log:
    """Print and append to build/reflex_run.log."""

    def __init__(self, path: Path | None = LOG_PATH):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def parse_v2(items) -> OrderedDict | None:
    """--v2 delay_ms=1.4 --v2 depress=0.78,893 -> {delay_ms: 1.4, depress: (0.78, 893.0)}; None when nothing was given."""
    if not items:
        return None
    out = OrderedDict()
    for it in items:
        k, _, v = str(it).partition("=")
        k = k.strip()
        if k not in ("delay_ms", "adapt", "depress"):
            raise ValueError(f"--v2 {it!r}: the switches are delay_ms, adapt, depress")
        vals = [float(x) for x in v.split(",") if x.strip()]
        out[k] = vals[0] if k == "delay_ms" else tuple(vals)
    return out


def set_v2(brain, props: dict | None, on: bool) -> None:
    """Switch the v2 properties of a cord.brain_props.FlyBrainProps on or off; a stock brain ignores an empty request."""
    if not props:
        return
    brain.delay_ms = float(props.get("delay_ms", 0.0)) if on else 0.0
    brain.adapt = props.get("adapt") if on else None
    brain.depress = props.get("depress") if on else None


def open_brain(device: str = "cuda", v2: dict | None = None):
    """ONE brain after the RAM rule; a FlyBrainProps (switches off = stock) when a V2 arm is requested, else the stock class."""
    free = free_ram_gb()
    if free < MIN_FREE_RAM_GB:
        raise MemoryError(f"only {free:.1f} GB free; the rule is > {MIN_FREE_RAM_GB} GB before loading a brain")
    if str(FLYBRAIN_ROOT) not in sys.path:
        sys.path.append(str(FLYBRAIN_ROOT))
    t0 = time.time()
    if v2:
        if device == "numpy":
            raise ValueError("the V2 arm needs the torch brain (--brain cuda or cpu)")
        from cord.brain_props import FlyBrainProps
        brain = FlyBrainProps(GRAPH, device=device)
    elif device == "numpy":
        import flysim
        brain = flysim.FlyBrain(GRAPH)
    else:
        import flysim_gpu
        brain = flysim_gpu.open(device, graph_path=GRAPH)
    print(f"free RAM {free:.1f} GB; {type(brain).__name__} on {device} loaded in {time.time() - t0:.1f} s: "
          f"{brain.n} neurons, {len(brain.indices):,} entries", flush=True)
    return brain


def open_proprio(body):
    from body import proprioception as pp
    return pp.Proprioception(pp.load_groups(), body.joints(), pp.measured_ranges())


def provenance_of(brain, poser, proprio, pools: Pools, device: str, seconds: float, v2=None) -> OrderedDict:
    return OrderedDict([
        ("when", time.strftime("%Y-%m-%dT%H:%M:%S")), ("device", device), ("brain_class", type(brain).__name__),
        ("v2_props", v2), ("graph", str(GRAPH)), ("graph_md5", file_md5(GRAPH)),
        ("n_neurons", int(brain.n)), ("n_entries", int(len(brain.indices))),
        ("n_vnc", int(vnc_mask(brain.superclass).sum())),
        ("body", poser.describe() if poser is not None else None),
        ("proprio", OrderedDict(n_groups=len(proprio.groups), n_cells=int(sum(len(g.indices) for g in proprio.groups)),
                                constants=OrderedDict((k, getattr(proprio.c, k)) for k in ("rate_max_hz", "position_base_hz", "velocity_saturation_rad_s", "contact_saturation_dyn", "contact_flag_load")))),
        ("pools", pools.to_json()), ("seconds", round(seconds, 1)),
        ("protocol_md5", protocol_md5()),
    ])


def analyze(build_dir: Path = BUILD, prefix: str = "reflex_openloop", arms=ARMS, write: bool = True,
            figure: bool = True, closed_prefix: str = "reflex_closedloop", provenance=None, pools: Pools | None = None) -> OrderedDict:
    """The json and figures from the saved npz files; no brain, no body (`pools` defaults to the stage-0 map)."""
    pools = Pools.load() if pools is None else pools
    arms_s, recs_by_arm, r5, schedule = OrderedDict(), OrderedDict(), None, DEFAULT_SCHEDULE
    for arm in list(arms) + ["R5"]:
        p = npz_path(arm, build_dir, prefix)
        if not p.exists():
            continue
        recs, schedule = load_open_npz(p)
        exp = expected_rates(schedule)
        s = [trial_summary(r, pools, schedule, exp) for r in recs]
        if arm == "R5":
            r5 = s
        else:
            arms_s[arm] = s
            recs_by_arm[arm] = recs
    closed = None
    cp = Path(build_dir) / f"{closed_prefix}.json"
    if cp.exists():
        closed = json.loads(cp.read_text(encoding="utf-8"))
    # the legs and seeds are the file's, not the protocol's defaults (a --quick file has fewer)
    every = [s for ss in arms_s.values() for s in ss]
    legs = list(OrderedDict((s["leg"], None) for s in every if s.get("direction") is not None)) or list(LEGS_TESTED)
    seeds = sorted({int(s["seed"]) for s in every}) or None
    res = summarise(arms_s, r5=r5, closed=closed, provenance=provenance, schedule=schedule, seeds=seeds, legs=legs)
    if write:
        write_result(res, Path(build_dir) / f"{prefix}.json")
    if figure and recs_by_arm:
        arm = "STANDING" if "STANDING" in recs_by_arm else next(iter(recs_by_arm))
        legs = res["arms"][arm]["legs"]
        figure_open(recs_by_arm[arm], res, pools, Path(build_dir) / ("reflex.png" if prefix == "reflex_openloop" else f"{prefix}.png"),
                    arm=arm, schedule=schedule, legs=legs,
                    also=(Path(build_dir) / "reflex_openloop.png") if prefix == "reflex_openloop" else None)
        cn = Path(build_dir) / f"{closed_prefix}.npz"
        if closed and closed.get("run") and cn.exists():
            figure_closed(load_closed_npz(cn), closed, Path(build_dir) / f"{closed_prefix}.png", legs=legs)
    return res


def print_report(res: dict) -> None:
    print(f"\nverdict (STANDING) = {res['verdict']}: {res['verdict_why']}")
    for arm, ev in res["arms"].items():
        if ev.get("verdict") == "NOT RUN":
            print(f"{arm}: NOT RUN ({ev.get('why')})")
            continue
        print(f"{arm}: {ev['name']} ({ev['why']}); R0 strict {ev['R0']['passed']} ({len(ev['R0']['failing'])} failing), "
              f"excluding contact {ev['R0']['passed_excluding_contact']}"
              f"{' -> VOID under the strict R0 reading' if ev.get('void_under_strict_R0') else ''}; "
              f"R4 {ev['R4']['passed']} tonic {ev['R4']['tonic_ok']} (max VNC active HOLD {ev['R4']['max_active_frac_hold_real']}, "
              f"REST on SILENT {ev['R4']['max_active_frac_rest_silent']})")
        for k, st in ev["R1"]["per_case"].items():
            R = st.get("R")
            se = st.get("SE")
            c = st["contralateral"].get("R")
            print(f"   {k:14s} R {R if R is None else round(R, 3)} SE {se if se is None else round(se, 3)} "
                  f"pass {st['passed']}  flexor part {None if st['flexor_part'] is None else round(st['flexor_part'], 3)} "
                  f"extensor part {None if st['extensor_part'] is None else round(st['extensor_part'], 3)}  contra R {c if c is None else round(c, 3)}")
        print(f"   R2 {ev['R2']['passed']} ({'defined' if ev['R2'].get('defined') else 'undefined'}); "
              f"R3 {ev['R3']['passed']} (scramble passes {ev['R3']['n_passing']}/{ev['R3']['n_cases']})")
    r5 = res.get("R5", {})
    if r5.get("per_group"):
        print("R5 (exploratory, never gating):")
        for k, st in r5["per_group"].items():
            print(f"   {k:22s} cells {st['cells']:.0f} R {None if st['R'] is None else round(st['R'], 3)} SE {None if st['SE'] is None else round(st['SE'], 3)} sign {st['sign']}")
    cl = res.get("closed_loop", {})
    print(f"closed loop: {cl.get('verdict') if cl.get('run') else 'not run: ' + str(cl.get('reason'))}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the knee reflex on the measured wiring (cord/PROTOCOL_REFLEX.md)")
    ap.add_argument("--brain", default="cuda", choices=("cuda", "cpu", "numpy"))
    ap.add_argument("--arms", nargs="+", default=["STANDING", "LOCAL"], choices=list(ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--legs", nargs="+", default=list(LEGS_TESTED), choices=list(LEG6))
    ap.add_argument("--no-r5", action="store_true", help="skip the exploratory R5 decomposition")
    ap.add_argument("--closed", action="store_true", help="run the closed loop after the open loop when its verdict allows")
    ap.add_argument("--v2", action="append", default=[], help="V2 arm switches, e.g. delay_ms=1.4 or depress=0.78,893")
    ap.add_argument("--quick", action="store_true", help="two seeds, T1 left, STANDING only; outputs under build/reflex_quick_*; not a result")
    ap.add_argument("--analyze", action="store_true", help="re-derive the json and figures from the saved npz, no brain")
    ap.add_argument("--build-dir", type=Path, default=BUILD)
    a = ap.parse_args(argv)
    prefix = "reflex_quick" if a.quick else "reflex_openloop"
    closed_prefix = "reflex_quick_closedloop" if a.quick else "reflex_closedloop"
    if a.analyze:
        res = analyze(a.build_dir, prefix=prefix, closed_prefix=closed_prefix)
        print_report(res)
        print(f"wrote {Path(a.build_dir) / (prefix + '.json')}")
        return 0
    if a.quick:
        a.seeds, a.legs, a.arms, a.no_r5 = [0, 1], ["T1_left"], ["STANDING"], True
    v2 = parse_v2(a.v2)
    if "V2" in a.arms and not v2:
        print("V2 arm asked for without --v2 switches: cord/brain_props.py builds every switch off by default (that is "
              "the stock brain), so the arm is reported as not run", flush=True)
    log = Log(Path(a.build_dir) / (prefix + "_run.log"))
    log(f"reflex run: brain {a.brain}, arms {a.arms}, seeds {a.seeds}, legs {a.legs}, r5 {not a.no_r5}, closed {a.closed}, "
        f"quick {a.quick}, protocol md5 {protocol_md5()}")
    from body.mujoco_body import MujocoBody
    body = MujocoBody(mode="force")
    poser = KinematicPoser(body)
    proprio = open_proprio(body)
    pools = Pools.load()
    brain = open_brain(a.brain, v2=v2 if "V2" in a.arms else None)
    vnc_idx = np.flatnonzero(vnc_mask(brain.superclass)).astype(np.int64)
    log(f"VNC {len(vnc_idx)} neurons; leg MNs {len(pools.leg)}; proprio groups {len(proprio.groups)}; "
        f"expected rates {dict((k, round(v, 2)) for k, v in expected_rates().items() if k != 'knee_range')}")
    t_start = time.time()
    arms_s, not_run = OrderedDict(), OrderedDict()
    for arm in a.arms:
        if arm == "V2":
            if not v2:
                not_run["V2"] = "no --v2 switches given; cord/brain_props.py defines no default v2 property (all off = stock)"
                continue
            set_v2(brain, v2, True)
        try:
            recs = run_arm(brain, poser, proprio, pools, vnc_idx, arm, seeds=a.seeds, legs=a.legs, verbose=True, log=log)
        finally:
            if arm == "V2":
                set_v2(brain, v2, False)
        save_open_npz(recs, npz_path(arm, a.build_dir, prefix), pools)
        arms_s[arm] = [trial_summary(r, pools) for r in recs]
        ev = evaluate_arm(arms_s[arm], seeds=a.seeds, legs=a.legs)
        log(f"{arm}: {ev['verdict']} ({ev['why']}); R0 {ev['R0']['passed']}; R4 max VNC active HOLD {ev['R4']['max_active_frac_hold_real']}")
    r5 = None
    if not a.no_r5:
        recs = run_r5(brain, poser, proprio, pools, vnc_idx, seeds=a.seeds, verbose=True, log=log)
        save_open_npz(recs, npz_path("R5", a.build_dir, prefix), pools)
        r5 = [trial_summary(r, pools) for r in recs]
    prov = provenance_of(brain, poser, proprio, pools, a.brain, time.time() - t_start, v2=v2)
    res = summarise(arms_s, r5=r5, provenance=prov, seeds=a.seeds, legs=a.legs, not_run=not_run, quick=a.quick)
    closed = OrderedDict(run=False, reason="--closed not given")
    if a.closed:
        drive_arm, verdict = None, res["verdict"]
        for arm in ("STANDING", "LOCAL", "V2"):
            v = res["arms"].get(arm, {}).get("verdict")
            if v in ("PASS", "ONE-SIDED"):
                drive_arm, verdict = arm, v
                break
        if drive_arm is None:
            closed = OrderedDict(run=False, reason=f"no arm's open-loop verdict is PASS or ONE-SIDED (STANDING: {res['verdict']})")
        else:
            body.close()
            if drive_arm == "V2":
                set_v2(brain, v2, True)
            try:
                closed = run_closed_loop(brain, proprio, pools, vnc_idx, verdict, drive_arm=drive_arm, seeds=a.seeds,
                                         legs=a.legs, build_dir=a.build_dir, log=log, prefix=closed_prefix)
            finally:
                if drive_arm == "V2":
                    set_v2(brain, v2, False)
            write_result(closed, Path(a.build_dir) / f"{closed_prefix}.json")
    res["closed_loop"] = closed
    res["provenance"]["seconds"] = round(time.time() - t_start, 1)
    out = write_result(res, Path(a.build_dir) / f"{prefix}.json")
    if arms_s:
        arm = "STANDING" if "STANDING" in arms_s else next(iter(arms_s))
        recs, _ = load_open_npz(npz_path(arm, a.build_dir, prefix))
        figure_open(recs, res, pools, Path(a.build_dir) / ("reflex.png" if not a.quick else "reflex_quick.png"), arm=arm,
                    legs=a.legs, also=(Path(a.build_dir) / "reflex_openloop.png") if not a.quick else None)
    if closed.get("run"):
        figure_closed(load_closed_npz(Path(closed["npz"])), closed, Path(a.build_dir) / f"{closed_prefix}.png", legs=a.legs)
    print_report(res)
    log(f"wrote {out} ({res['n_trials']} trials, {res['provenance']['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
