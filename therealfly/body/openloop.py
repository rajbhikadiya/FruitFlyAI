"""
Stage 2: the brain moves the body, open loop.

Why this stage exists. Stage 1 asked the wiring alone whether the cord
produces a walking rhythm under the brain's walking descending neurons.
Stage 2 asks the next cheap question: when those motor neuron rates are
turned into joint torque on the MuJoCo fly through the stage-0 map, does
the body stand, do the legs cycle, does it go anywhere? Nothing here plans
a posture or a gait; the coupling is a fixed arithmetic of rates, the body
is physics, and whatever happens is recorded, scored against metrics that
were fixed before the first run, and rendered so the video can contradict
the numbers.

This module is the runner and the scorer. The brain, the body and the
coupling are handed in and only their contracts are relied on:

  brain     flysim.FlyBrain or the GPU drop-in (flysim_gpu.open(device)):
            run(drive, steps, gains, record, seed, spike_log, state) ->
            {pool: per-neuron Hz, "_state": ..., "_total_hz", "_spikes_per_sec"};
            .types (str[N]) to find DNa01/DNa02; .superclass and .indices
            for the SCRAMBLED wiring; .p.dt (ms) for the timing.
  body      joints() -> [{name, actuator, ctrl_range, axis, leg, joint_type,
            range?}], set_ctrl({name: value}), step(dt_s), state() ->
            {joint_angles, joint_velocities, contacts, body_height,
            body_pitch, body_roll, xy_position, forward_velocity},
            render(camera) -> RGB, and reset() if it can be re-used.
  coupling  pools (or record): {pool name: neuron index array} that the
            brain records; reset(); step({pool: Hz array}, dt_s) ->
            {actuator or joint name: ctrl}. body/coupling.py implements it.
  proprio   (stage 3) reset(); drive(body_state) -> {neuron index tuple: Hz}
            merged into the brain's drive. body/proprioception.py.

MEASURED (from the simulator and the stage-1 module, not chosen here):
  dt          0.2 ms per LIF step (brain.p.dt), so 10 ms of body time is
              50 LIF steps; the runner reads dt and refuses a brain whose
              dt does not divide the physics step.
  drive       DNa01 + DNa02, both sides, 150 Hz Poisson (cord.rhythm).
  SCRAMBLED   cord.rhythm.scramble_vnc_targets on cord.rhythm.vnc_mask:
              every entry whose target is in the VNC has its target
              permuted among such entries (out-degree, weights and VNC
              in-degrees preserved), seeded by (seed, 1). Imported, so the
              control is the same wiring stage 1 used.

CHOSEN (fixed before any data; module constants below):
  timing      physics step 10 ms; per step the brain runs 50 LIF steps with
              its state carried, so brain time equals body time. No warm-up:
              the brain starts from rest with the drive on at t = 0 (an
              undriven LIF at rest is silent, so stage 1's silent warm-up
              would change nothing). The body starts in its default pose.
              With proprioception, the sensory drive of step k is computed
              from the body state at the end of step k-1 (a 10 ms delay).
  trial       5 s; DRIVE, SCRAMBLED, NODRIVE; seeds 0-3, the same for the
              LIF rng in every condition. Everything is recorded per step
              to build/openloop_<condition>_<seed>.npz.
  NODRIVE     the passive-body control, not a spontaneous-activity control:
              flysim's LIF has no noise term (its only random draw is the
              Poisson external drive), so a brain with no descending drive
              is silent, every pool is 0 Hz and every ctrl sits at rest
              for the whole trial. What NODRIVE measures is the MuJoCo
              model under gravity and its joint springs with zero torque,
              and it is reported as that.
  signs       the coupling is built with the measured signs of
              build/sign_map.json (body/signs.py); the runner refuses to
              run on the +1 placeholders unless told to (--placeholder-signs),
              because the knee's placeholder is known to be inverted, and
              it records which signs a trial ran with in its meta.
  S1 stands   body_height >= 0.70 x its initial value at every step.
              time_standing is the time of the first violation (or the
              trial length); it is what stage 3's P1 compares.
  S2 cycles   per leg, the model's tibia joint (the knee; the joint stage 1
              scored; the first joint of the leg if a body has no tibia).
              The angle is high-passed by subtracting a centred 0.5 s
              moving average (drift from sinking is not a rhythm), then the
              normalised autocorrelation at lags 7-20 samples (15-5 Hz at
              100 Hz). The peak is a strict local maximum in the band and
              its size is its prominence: the autocorrelation at the peak
              lag minus the minimum autocorrelation at any shorter positive
              lag. A joint angle is smooth, so a leg that merely drifts has
              an autocorrelation near 1 at every short lag and a ripple
              there is a "local maximum" without a trough; a cycle has a
              trough at half its period. (Stage 1 used the bare height on
              spike counts, which are not smooth; on synthetic angles the
              bare height passed a slowly folding leg, so prominence was
              fixed before any body was run.) The largest prominence in the
              band must exceed the 95th percentile of the same statistic on
              200 surrogates made by permuting the samples in time and
              high-passing the permuted series the same way, so that with
              no rhythm the observed series and its surrogates are
              exchangeable (rng seeded (seed, 3); a surrogate with no local
              maximum contributes the prominence of its band maximum). The
              peak scored is the fundamental: the first strict local
              maximum at any positive lag whose prominence exceeds that
              threshold, and it must lie in the band, so a 20 or 30 Hz
              tremor (first significant peak at lag 5 or 3) is not read as
              a 10 Hz cycle through a later period. A leg with no
              significant peak, a flat angle or no joint fails. S2 passes
              when at least 4 of 6 legs pass.
              DEVIATIONS from the written preregistration ("joint-angle
              autocorrelation peak in 5-15 Hz above the 95th percentile of
              200 time-shuffled surrogates"): the high-pass, the prominence
              in place of the height, and the fundamental rule are three
              changes to that sentence. They were fixed on synthetic angles
              before any body was run and are listed, with their reasons,
              in DEVIATIONS below and in every trial's meta and the summary
              (constants.deviations). So that a reader can apply the
              written rule, the bare statistic (band maximum of the
              autocorrelation of the mean-removed angle, no high-pass, no
              prominence, no fundamental rule, against the 95th percentile
              of the same on 200 permutations, rng (seed, 4)) is reported
              next to it for every leg under per_leg[...]["bare"], with
              legs_passing_bare per trial and per condition. It never gates.
  S3 progress forward displacement = the integral of the body's
              forward_velocity over the trial (cm); the planar displacement
              |xy(T) - xy(0)| and path length are reported next to it.
  S4 control  SCRAMBLED fails S2 on every seed (S4_MAX_SCRAMBLED_PASSING =
              0), as the preregistration words it. A first draft of this
              module read the sentence with the one-seed margin the DRIVE
              rule has (at most 1 of 4 passing); that margin was not in the
              written rule and was removed before any stage-2 trial was
              scored. Stage 1 found the same scramble reproducing the
              cord's band rhythm on 5 of 6 seeds, so the margin would have
              mattered.
  PASS        S2 on at least 3 of 4 DRIVE seeds AND S4. S1 and S3 are
              reported, never gated. Falling over is reported.
  P1 (stage 3) mean time_standing(DRIVE+PROPRIO) - mean time_standing(DRIVE)
              > 2 x SE of that difference over the 4 seeds, SE from the two
              per-condition standard errors added in quadrature.

Run:  py -m body.openloop [--device numpy|cuda|cpu] [--seconds 5] [--seeds 0 1 2 3]
      (loads ONE brain, needs > 6 GB free RAM, needs body/mujoco_body.py,
      body/coupling.py and build/sign_map.json from `py -m body.signs`;
      writes build/openloop_*.npz|mp4 and build/openloop_summary.json)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SUMMARY = BUILD / "openloop_summary.json"
from therealfly.data import FLYBRAIN_ROOT

# stage 1's wiring control and drive are imported so the control here is
# the one stage 1 used; a local copy of the two shuffle functions exists
# only for the case that cord/rhythm.py is absent (it was present when
# this was written, and the copy is line-for-line the same rule).
try:
    from cord import rhythm as _rhythm
    vnc_mask = _rhythm.vnc_mask
    scramble_vnc_targets = _rhythm.scramble_vnc_targets
    autocorr = _rhythm.autocorr
    DRIVE_TYPES = tuple(_rhythm.DRIVE_TYPES)
    DRIVE_HZ = float(_rhythm.DRIVE_HZ)
    SCRAMBLE_SOURCE = "cord.rhythm"
except ImportError:  # pragma: no cover - only without the sibling module
    _rhythm = None
    SCRAMBLE_SOURCE = "body.openloop (local copy of the stage-1 rule)"
    DRIVE_TYPES = ("DNa01", "DNa02")
    DRIVE_HZ = 150.0

    def vnc_mask(superclass):
        sc = np.asarray(superclass).astype(str)
        return np.array([s.startswith("vnc_") or ("ascending" in s) for s in sc], dtype=bool)

    def scramble_vnc_targets(indices, vnc, seed):
        idx = np.asarray(indices)
        pos = np.flatnonzero(vnc[idx])
        rng = np.random.default_rng([int(seed), 1])
        out = idx.copy()
        out[pos] = idx[pos][rng.permutation(len(pos))]
        return out

    def autocorr(x, max_lag):
        x = np.asarray(x, dtype=np.float64)
        x = x - x.mean()
        denom = float(np.dot(x, x))
        if denom <= 0.0:
            return None
        full = np.correlate(x, x, mode="full")[len(x) - 1:]
        return full[: max_lag + 1] / denom

# ---- preregistered constants (fixed before any data) ----------------------
PHYSICS_DT_S = 0.010
SECONDS = 5.0
SEEDS = (0, 1, 2, 3)
CONDITIONS = ("DRIVE", "SCRAMBLED", "NODRIVE")
BASE_CONDITIONS = ("DRIVE", "SCRAMBLED", "NODRIVE")
FLAGS = ("PROPRIO",)
S1_HEIGHT_FRACTION = 0.70
S2_JOINT = "tibia"
S2_BAND_HZ = (5.0, 15.0)
S2_HIGHPASS_S = 0.5
S2_N_SURROGATES = 200
S2_PERCENTILE = 95.0
S2_MIN_LEGS = 4
S2_MIN_DRIVE_SEEDS = 3
S4_MAX_SCRAMBLED_PASSING = 0    # "SCRAMBLED fails S2": on every seed (see the docstring for the removed margin)
P1_SE_MULTIPLE = 2.0
MIN_FREE_RAM_GB = 6.0
RENDER_EVERY = 2                # frames every 2nd physics step -> 50 fps
VIDEO_SIZE = (640, 480)
VIDEO_CAMERA = "track1"         # a flybody camera that follows the fly
LEG6 = ("T1_left", "T1_right", "T2_left", "T2_right", "T3_left", "T3_right")

# The written preregistration of S2, and the three ways the implemented statistic
# departs from it. Fixed on synthetic angles before any body was run; carried in
# every trial's meta and in the summary so that no verdict rests on an unlogged rule.
S2_PREREGISTERED = ("at least 4 of 6 legs show a joint-angle autocorrelation peak in 5-15 Hz above the 95th "
                    "percentile of 200 time-shuffled surrogates")
DEVIATIONS = [
    OrderedDict(metric="S2", what="high-pass",
                preregistered="the autocorrelation of the joint angle",
                implemented="the autocorrelation of the angle minus its centred 0.5 s moving average; the surrogates "
                            "are permuted then high-passed the same way",
                why="a leg that sinks or folds once over the trial has an autocorrelation near 1 at every short lag, "
                    "and on synthetic angles with no cycle a band maximum there passed the written rule",
                when="before any body trial, on synthetic angles (tests/test_openloop.py TestS2)"),
    OrderedDict(metric="S2", what="prominence",
                preregistered="the peak's height above the surrogate 95th percentile",
                implemented="the peak's prominence, r[k] minus the minimum of r at lags 1..k, at a strict local "
                            "maximum, against the same statistic on the surrogates",
                why="a smooth angle's autocorrelation ripples near 1 at short lags; a local maximum without a "
                    "trough before it is not a cycle, and prominence is zero for it",
                when="before any body trial, on synthetic angles"),
    OrderedDict(metric="S2", what="fundamental",
                preregistered="a peak in the band",
                implemented="the first significant strict local maximum at any lag up to the band's slow edge must "
                            "itself lie in the band",
                why="a 20 or 30 Hz tremor's second or third period falls in 5-15 Hz; stage 1's post-mortem names "
                    "the harmonic read through M1",
                when="before any body trial, on synthetic angles"),
]
S2_BARE = ("reported, never gating: the band maximum of the autocorrelation of the mean-removed angle (no "
           "high-pass, no prominence, no fundamental rule) against the 95th percentile of the same on 200 "
           "permutations of the samples, rng (seed, 4); per_leg[...]['bare'], legs_passing_bare")
NODRIVE_NOTE = ("passive-body control: no descending and no proprioceptive drive; flysim's LIF has no noise term "
                "(its only random draw is the Poisson external drive), so the brain is silent, every pool is 0 Hz "
                "and every ctrl holds rest for the whole trial. A NODRIVE outcome is a property of the MuJoCo model "
                "under gravity and its joint springs, not of the connectome's background activity.")

CONSTANTS = OrderedDict([
    ("physics_dt_s", PHYSICS_DT_S), ("seconds", SECONDS), ("seeds", list(SEEDS)),
    ("conditions", list(CONDITIONS)), ("drive_types", list(DRIVE_TYPES)), ("drive_hz", DRIVE_HZ),
    ("warmup", "none: drive on from t = 0, brain from rest"),
    ("scramble", "cord.rhythm.scramble_vnc_targets on cord.rhythm.vnc_mask, rng (seed, 1)"),
    ("scramble_source", SCRAMBLE_SOURCE),
    ("s1_height_fraction", S1_HEIGHT_FRACTION),
    ("s2_joint", S2_JOINT), ("s2_band_hz", list(S2_BAND_HZ)), ("s2_highpass_s", S2_HIGHPASS_S),
    ("s2_n_surrogates", S2_N_SURROGATES), ("s2_percentile", S2_PERCENTILE),
    ("s2_statistic", "prominence of the most prominent strict local maximum of the autocorrelation in the band: "
                     "r[k] - min r[1..k]"),
    ("s2_surrogate", "permutation of the samples of the raw angle, then the same high-pass, rng (seed, 3)"),
    ("s2_fundamental", "the peak scored is the first strict local maximum at any positive lag whose prominence "
                       "exceeds the surrogate threshold; it must lie in the band"),
    ("s2_min_legs", S2_MIN_LEGS), ("s2_min_drive_seeds", S2_MIN_DRIVE_SEEDS),
    ("s2_preregistered", S2_PREREGISTERED),
    ("s2_bare", S2_BARE),
    ("deviations", DEVIATIONS),
    ("s3", "integral of forward_velocity over the trial; planar displacement reported"),
    ("s4", "SCRAMBLED fails S2 on every seed"),
    ("s4_max_scrambled_passing", S4_MAX_SCRAMBLED_PASSING),
    ("nodrive", NODRIVE_NOTE),
    ("p1_se_multiple", P1_SE_MULTIPLE),
    ("render_every", RENDER_EVERY), ("video_size", list(VIDEO_SIZE)), ("video_camera", VIDEO_CAMERA),
    ("gains", "none (stock brain)"),
])

_LEG_RE = re.compile(r"(?:^|[_ /-])(T[123])[_ /-]?(left|right|L|R)(?:$|[_ /-])")
_SIDE = {"l": "left", "r": "right", "left": "left", "right": "right"}


def leg_key(s) -> str | None:
    """'tibia_T1_left', 'T1L', 'T1_R', ('T1', 'left') -> 'T1_left'; None when no leg and side are in it."""
    if isinstance(s, (tuple, list)) and len(s) == 2:
        s = f"{s[0]}_{s[1]}"
    mo = _LEG_RE.search(str(s))
    if not mo:
        return None
    return f"{mo.group(1)}_{_SIDE[mo.group(2).lower()]}"


# ---- conditions -------------------------------------------------------------

def parse_condition(condition: str):
    """'DRIVE+PROPRIO' -> ('DRIVE', {'PROPRIO'}); the base must be one of BASE_CONDITIONS."""
    parts = [p.strip().upper() for p in str(condition).split("+") if p.strip()]
    if not parts or parts[0] not in BASE_CONDITIONS:
        raise ValueError(f"condition {condition!r}: base must be one of {BASE_CONDITIONS}")
    flags = set(parts[1:])
    bad = flags - set(FLAGS)
    if bad:
        raise ValueError(f"condition {condition!r}: unknown flags {sorted(bad)}; known {FLAGS}")
    return parts[0], flags


def condition_name(base: str, flags) -> str:
    return "+".join([base] + sorted(flags))


# ---- the brain side ---------------------------------------------------------

def lif_steps_per_physics_step(brain, physics_dt_s: float = PHYSICS_DT_S) -> int:
    """
    50 for the stock brain (dt 0.2 ms). Read from brain.p.dt so a brain with
    another dt is refused rather than silently run at the wrong speed.
    """
    dt_ms = float(getattr(getattr(brain, "p", None), "dt", 0.2))
    steps = physics_dt_s * 1000.0 / dt_ms
    n = int(round(steps))
    if abs(steps - n) > 1e-6 or n < 1:
        raise ValueError(f"brain dt {dt_ms} ms does not divide the physics step {physics_dt_s * 1000} ms")
    return n


def descending_indices(brain, types=DRIVE_TYPES) -> np.ndarray:
    """Indices of the walking descending neurons by their MANC type string (both sides)."""
    t = np.asarray(brain.types).astype(str)
    idx = np.flatnonzero(np.isin(t, list(types))).astype(np.int64)
    if len(idx) == 0:
        raise KeyError(f"no neuron of types {types} in this brain")
    return idx


def base_drive(brain, base: str, drive_types=DRIVE_TYPES) -> dict:
    """{neuron tuple: Hz} for DRIVE and SCRAMBLED; {} for NODRIVE."""
    if base == "NODRIVE":
        return {}
    return {tuple(int(i) for i in descending_indices(brain, drive_types)): DRIVE_HZ}


@contextmanager
def wired(brain, base: str, seed: int):
    """
    The brain's wiring for one trial. SCRAMBLED swaps brain.indices for the
    degree-preserving VNC-target shuffle for the duration of the block and
    restores the original after, whatever happens inside. A brain that
    keeps a device copy of the operator (the GPU drop-in) is told to rebuild
    it on both swaps through its _build_operator hook, so one line of the
    runner serves both classes.
    """
    if base != "SCRAMBLED":
        yield None
        return
    original = brain.indices
    rebuild = getattr(brain, "_build_operator", None)
    brain.indices = scramble_vnc_targets(original, vnc_mask(brain.superclass), seed)
    if rebuild is not None:
        rebuild()
    try:
        yield brain.indices
    finally:
        brain.indices = original
        if rebuild is not None:
            rebuild()


def coupling_pools(coupling) -> OrderedDict:
    """
    The neuron pools the brain must record for this coupling, as int64
    arrays: body.coupling.Coupling.record() (a method), or a `record` /
    `pools` dict whose values are index arrays or objects with .index_array.
    """
    rec = getattr(coupling, "record", None)
    if callable(rec):
        rec = rec()
    if rec is None:
        rec = getattr(coupling, "pools", None)
    if rec is None:
        raise AttributeError("coupling needs record() or a `pools` dict of {name: neuron index array}")
    out = OrderedDict()
    for k, v in rec.items():
        v = getattr(v, "index_array", v)
        out[str(k)] = np.asarray(v, dtype=np.int64).ravel()
    return out


# ---- the body side ----------------------------------------------------------

def leg_of(entry) -> str | None:
    """'T1_left' from a joint dict ({name, leg, side}, side L/R or left/right) or a bare name; None if not a leg joint."""
    if isinstance(entry, dict):
        leg, side = entry.get("leg"), entry.get("side")
        if leg and side:
            return leg_key(f"{leg}_{side}")
        if leg and leg_key(str(leg)):
            return leg_key(str(leg))
        return leg_key(str(entry.get("name", "")))
    return leg_key(str(entry))


def s2_joint_per_leg(joint_names, joint_key: str = S2_JOINT) -> OrderedDict:
    """
    {leg: joint name} scored by S2: the joint named `<joint_key>_<leg>`,
    else the first joint whose name holds `joint_key` and ends with the leg,
    else the first joint of that leg (disclosed in the metrics), else None.
    """
    names = [str(n) for n in joint_names]
    out = OrderedDict()
    for leg in LEG6:
        exact = f"{joint_key}_{leg}"
        if exact in names:
            out[leg] = exact
            continue
        cand = [n for n in names if joint_key in n and n.endswith(f"_{leg}")]
        if cand:
            out[leg] = cand[0]
            continue
        any_ = [n for n in names if leg_of(n) == leg]
        out[leg] = any_[0] if any_ else None
    return out


def _vector(value, names, default=np.nan) -> np.ndarray:
    """A float vector in `names` order from a dict, an array or None."""
    n = len(names)
    if value is None:
        return np.full(n, default, dtype=np.float64)
    if isinstance(value, dict):
        return np.array([float(value.get(k, default)) if value.get(k, None) is not None else default for k in names],
                        dtype=np.float64)
    a = np.asarray(value, dtype=np.float64).ravel()
    if len(a) != n:
        raise ValueError(f"expected {n} values, got {len(a)}")
    return a


def _scalar(v) -> float:
    """A contact value as a float: a force, a bool, or a dict holding one (its first finite number)."""
    if isinstance(v, dict):
        for x in v.values():
            try:
                return float(x)
            except (TypeError, ValueError):
                continue
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _contacts(value) -> np.ndarray:
    """Six floats in LEG6 order from {leg: force|bool|dict} (leg as 'T1_left', 'T1L' or ('T1','left')) or an array."""
    if isinstance(value, dict):
        flat = {}
        for k, v in value.items():
            key = leg_key(k)
            if key is not None:
                flat[key] = _scalar(v)
        return np.array([flat.get(leg, 0.0) for leg in LEG6], dtype=np.float64)
    return _vector(value, LEG6, default=0.0)


def state_row(st: dict, joint_names) -> OrderedDict:
    """One recorded row from body.state(), every field a float array."""
    xy = st.get("xy_position")
    xy = np.full(2, np.nan) if xy is None else np.asarray(xy, dtype=np.float64).ravel()[:2]
    return OrderedDict([
        ("joint_angles", _vector(st.get("joint_angles"), joint_names)),
        ("joint_velocities", _vector(st.get("joint_velocities"), joint_names)),
        ("contacts", _contacts(st.get("contacts"))),
        ("body_height", float(st.get("body_height", np.nan))),
        ("body_pitch", float(st.get("body_pitch", np.nan))),
        ("body_roll", float(st.get("body_roll", np.nan))),
        ("xy_position", xy),
        ("forward_velocity", float(st.get("forward_velocity", np.nan))),
    ])


def reset_body(body) -> None:
    r = getattr(body, "reset", None)
    if r is not None:
        r()


def joint_ranges(joints) -> dict:
    """{joint name: (lo, hi)} rad where the body gives a range (for the panel's fixed y axes)."""
    out = {}
    for j in joints:
        rng = j.get("range") or j.get("range_rad") or j.get("joint_range")
        if rng is not None and len(rng) == 2 and rng[1] > rng[0]:
            out[str(j["name"])] = (float(rng[0]), float(rng[1]))
    return out


# ---- metrics ------------------------------------------------------------------

def s1_stands(height, initial_height: float, dt_s: float = PHYSICS_DT_S,
              fraction: float = S1_HEIGHT_FRACTION) -> OrderedDict:
    """S1: the body height never drops below `fraction` of the initial height."""
    h = np.asarray(height, dtype=np.float64)
    thr = fraction * float(initial_height)
    res = OrderedDict(initial_height=float(initial_height), threshold=thr,
                      min_height=float(np.nanmin(h)) if len(h) else float("nan"),
                      final_height=float(h[-1]) if len(h) else float("nan"))
    if not np.isfinite(initial_height) or len(h) == 0:
        res.update(passed=False, time_standing_s=0.0, reason="no body height recorded")
        return res
    below = np.flatnonzero(~(h >= thr))
    if len(below) == 0:
        res.update(passed=True, time_standing_s=len(h) * dt_s, reason="height above threshold throughout")
    else:
        res.update(passed=False, time_standing_s=float(below[0]) * dt_s,
                   reason=f"height fell below {fraction:.0%} of the initial height at {below[0] * dt_s:.2f} s")
    return res


def highpass(x, fs: float, window_s: float = S2_HIGHPASS_S) -> np.ndarray:
    """x minus its centred moving average over window_s (edges normalised by the samples present)."""
    x = np.asarray(x, dtype=np.float64)
    w = max(1, int(round(window_s * fs)))
    if w >= len(x) or w <= 1:
        return x - x.mean()
    k = np.ones(w)
    num = np.convolve(x, k, mode="same")
    den = np.convolve(np.ones_like(x), k, mode="same")
    return x - num / den


def band_lags(fs: float, band_hz=S2_BAND_HZ):
    """(lo, hi) lag in samples for the band: 15 Hz -> 7, 5 Hz -> 20 at 100 Hz."""
    return int(round(fs / band_hz[1])), int(round(fs / band_hz[0]))


def prominence(r, k: int) -> float:
    """r[k] minus the minimum of r at lags 1..k: how far the peak rises out of the trough before it."""
    return float(r[k] - r[1: k + 1].min())


def most_prominent_local_max(r, lo: int, hi: int):
    """(lag, height, prominence) of the strict local maximum at lags lo..hi with the largest prominence, or None."""
    best = None
    for k in range(max(lo, 1), min(hi, len(r) - 2) + 1):
        if r[k] > r[k - 1] and r[k] > r[k + 1]:
            p = prominence(r, k)
            if best is None or p > best[2]:
                best = (k, float(r[k]), p)
    return best


def surrogate_statistic(r, lo: int, hi: int) -> float:
    """The prominence a surrogate contributes: of its best local maximum, else of its band maximum."""
    lm = most_prominent_local_max(r, lo, hi)
    if lm is not None:
        return lm[2]
    return prominence(r, lo + int(np.argmax(r[lo: hi + 1])))


def band_max(r, lo: int, hi: int):
    """(lag, height) of the largest autocorrelation in the band: the written rule's peak."""
    k = lo + int(np.argmax(r[lo: hi + 1]))
    return k, float(r[k])


def leg_cycles_bare(x, fs: float, seed: int = 0, band_hz=S2_BAND_HZ, n_surrogates: int = S2_N_SURROGATES,
                    percentile: float = S2_PERCENTILE) -> OrderedDict:
    """
    S2 as the preregistration words it, for the record next to the
    implemented statistic: the band maximum of the autocorrelation of the
    mean-removed angle, no high-pass, no prominence, no fundamental rule,
    against the 95th percentile of the same maximum on time-shuffled
    surrogates (rng (seed, 4), a stream of its own so the implemented
    statistic's surrogates are untouched). Never gates.
    """
    x = np.asarray(x, dtype=np.float64)
    lo, hi = band_lags(fs, band_hz)
    res = OrderedDict(statistic="band maximum of the autocorrelation of the mean-removed angle (the written rule)")
    r = autocorr(x, hi + 1) if len(x) >= hi + 3 and np.all(np.isfinite(x)) else None
    if r is None:
        res.update(evaluable=False, passed=False, peak_lag=None, peak_hz=None, band_max=None, threshold=None)
        return res
    k, h = band_max(r, lo, hi)
    rng = np.random.default_rng([int(seed), 4])
    surr = np.empty(n_surrogates)
    for i in range(n_surrogates):
        rs = autocorr(rng.permutation(x), hi + 1)
        surr[i] = band_max(rs, lo, hi)[1] if rs is not None else 0.0
    thr = float(np.percentile(surr, percentile))
    res.update(evaluable=True, passed=bool(h > thr), peak_lag=int(k), peak_hz=fs / k, band_max=h, threshold=thr)
    return res


def leg_cycles(angle, fs: float, seed: int = 0, band_hz=S2_BAND_HZ, n_surrogates: int = S2_N_SURROGATES,
               percentile: float = S2_PERCENTILE, highpass_s: float = S2_HIGHPASS_S) -> OrderedDict:
    """
    S2 for one leg's joint angle sampled at fs: the most prominent strict
    local maximum of the autocorrelation in the band, on the high-passed
    angle, against the same statistic on time-shuffled surrogates.
    """
    x = np.asarray(angle, dtype=np.float64)
    lo, hi = band_lags(fs, band_hz)
    max_lag = hi + 1
    res = OrderedDict(n_samples=int(len(x)), band_lags=[lo, hi], fs=float(fs))
    res["bare"] = leg_cycles_bare(x, fs, seed=seed, band_hz=band_hz, n_surrogates=n_surrogates, percentile=percentile)
    if len(x) < max_lag + 2 or not np.all(np.isfinite(x)):
        res.update(evaluable=False, passed=False, reason="too short or not finite",
                   peak_lag=None, peak_hz=None, peak_height=None, threshold=None)
        return res
    xh = highpass(x, fs, highpass_s)
    r = autocorr(xh, max_lag)
    if r is None:
        res.update(evaluable=False, passed=False, reason="flat angle",
                   peak_lag=None, peak_hz=None, peak_height=None, threshold=None)
        return res
    peak = most_prominent_local_max(r, lo, hi)
    rng = np.random.default_rng([int(seed), 3])
    surr = np.empty(n_surrogates)
    for i in range(n_surrogates):
        rs = autocorr(highpass(rng.permutation(x), fs, highpass_s), max_lag)
        surr[i] = surrogate_statistic(rs, lo, hi) if rs is not None else 0.0
    thr = float(np.percentile(surr, percentile))
    res["evaluable"] = True
    res["threshold"] = thr
    res["surrogate_median"] = float(np.median(surr))
    res["band_max"] = float(r[lo: hi + 1].max())
    res["band_peak"] = (None if peak is None else
                        OrderedDict(lag=int(peak[0]), hz=fs / peak[0], height=peak[1], prominence=peak[2]))
    # the fundamental: the first strict local maximum at any positive lag up to the
    # band's slow edge whose prominence beats the threshold; a ripple at a short lag
    # has no prominence and is skipped, a 20 or 30 Hz tremor's own period is not
    maxima = [(j, float(r[j]), prominence(r, j)) for j in range(1, min(hi, len(r) - 2) + 1)
              if r[j] > r[j - 1] and r[j] > r[j + 1]]
    significant = [m for m in maxima if m[2] > thr]
    if not significant:
        res.update(passed=False, reason="no autocorrelation peak rises above the surrogate threshold at any lag up to the band",
                   peak_lag=None, peak_hz=None, peak_height=None, peak_prominence=None)
        return res
    k, h, prom = significant[0]
    res.update(peak_lag=int(k), peak_hz=fs / k, peak_height=h, peak_prominence=prom)
    if k < lo:
        res.update(passed=False, reason=f"the fundamental is at {fs / k:.1f} Hz, faster than the band")
    else:
        res.update(passed=True, reason="fundamental in the band and above the surrogate threshold")
    return res


def s2_legs_cycle(angles_by_leg: dict, fs: float, seed: int = 0, min_legs: int = S2_MIN_LEGS) -> OrderedDict:
    """S2 over the six legs ({leg: angle series}; a missing leg fails)."""
    per_leg = OrderedDict()
    for leg in LEG6:
        a = angles_by_leg.get(leg)
        if a is None:
            per_leg[leg] = OrderedDict(evaluable=False, passed=False, reason="no joint for this leg",
                                       peak_hz=None, peak_height=None, threshold=None,
                                       bare=OrderedDict(evaluable=False, passed=False))
        else:
            per_leg[leg] = leg_cycles(a, fs, seed=seed)
    passing = [leg for leg in LEG6 if per_leg[leg]["passed"]]
    passing_bare = [leg for leg in LEG6 if per_leg[leg]["bare"]["passed"]]
    return OrderedDict(passed=len(passing) >= min_legs, legs_passing=len(passing), legs=passing,
                       required=min_legs,
                       passed_bare=len(passing_bare) >= min_legs, legs_passing_bare=len(passing_bare),
                       legs_bare=passing_bare, bare_note=S2_BARE, per_leg=per_leg)


def s3_progress(forward_velocity, dt_s: float = PHYSICS_DT_S, xy=None) -> OrderedDict:
    """S3: forward displacement (cm) as the integral of forward velocity; planar path reported."""
    v = np.asarray(forward_velocity, dtype=np.float64)
    res = OrderedDict(forward_cm=float(np.nansum(v) * dt_s) if len(v) else 0.0,
                      mean_forward_velocity_cm_s=float(np.nanmean(v)) if len(v) else 0.0)
    if xy is not None:
        p = np.asarray(xy, dtype=np.float64)
        if p.ndim == 2 and len(p) >= 1 and np.all(np.isfinite(p)):
            res["xy_displacement_cm"] = float(np.linalg.norm(p[-1] - p[0]))
            res["xy_path_length_cm"] = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0
    return res


def s4_control(scrambled_s2_passed, max_passing: int = S4_MAX_SCRAMBLED_PASSING) -> OrderedDict:
    """S4: SCRAMBLED passes S2 on at most `max_passing` seeds."""
    flags = [bool(x) for x in scrambled_s2_passed]
    n = sum(flags)
    return OrderedDict(passed=(len(flags) > 0 and n <= max_passing), scrambled_seeds_passing=n,
                       scrambled_seeds=len(flags), max_passing=max_passing)


def stage_pass(drive_s2_passed, s4: dict, min_drive_seeds: int = S2_MIN_DRIVE_SEEDS) -> OrderedDict:
    n = sum(bool(x) for x in drive_s2_passed)
    return OrderedDict(passed=bool(n >= min_drive_seeds and s4["passed"]), drive_seeds_passing_s2=n,
                       required=min_drive_seeds, s4=bool(s4["passed"]),
                       rule=f"S2 on >= {min_drive_seeds}/{len(list(drive_s2_passed))} DRIVE seeds AND S4 "
                            f"(SCRAMBLED passes S2 on <= {s4['max_passing']} seeds)")


def p1_proprioception(times_with, times_without, se_multiple: float = P1_SE_MULTIPLE) -> OrderedDict:
    """P1: time standing with proprioception exceeds without by more than se_multiple x SE of the difference."""
    a = np.asarray(times_with, dtype=np.float64)
    b = np.asarray(times_without, dtype=np.float64)

    def se(x):
        return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")

    diff = float(a.mean() - b.mean()) if len(a) and len(b) else float("nan")
    se_d = float(np.sqrt(se(a) ** 2 + se(b) ** 2)) if len(a) > 1 and len(b) > 1 else float("nan")
    passed = bool(np.isfinite(se_d) and diff > se_multiple * se_d)
    return OrderedDict(passed=passed, mean_with_s=float(a.mean()) if len(a) else None,
                       mean_without_s=float(b.mean()) if len(b) else None, difference_s=diff,
                       se_difference_s=se_d, se_multiple=se_multiple, n_with=int(len(a)), n_without=int(len(b)))


def trial_metrics(rec: dict) -> OrderedDict:
    """S1-S3 from one trial's recording (the dict run_trial builds, or load_trial's)."""
    meta = rec["meta"] if isinstance(rec.get("meta"), dict) else json.loads(str(rec["meta_json"]))
    dt = float(meta["physics_dt_s"])
    fs = 1.0 / dt
    names = [str(n) for n in rec["joint_names"]]
    seed = int(meta["seed"])
    m = OrderedDict()
    m["S1"] = s1_stands(rec["body_height"], float(meta["initial_body_height"]), dt)
    joints = s2_joint_per_leg(names)
    angles = {}
    for leg, jn in joints.items():
        if jn is not None:
            angles[leg] = np.asarray(rec["joint_angles"])[:, names.index(jn)]
    m["S2"] = s2_legs_cycle(angles, fs, seed=seed)
    m["S2"]["joints"] = joints
    m["S2"]["joint_note"] = ("tibia joint per leg" if all(j and j.startswith(S2_JOINT + "_") for j in joints.values())
                             else "fallback joints used for some legs (no tibia joint): see joints")
    xy = np.asarray(rec["xy_position"], dtype=np.float64)
    if rec.get("initial_xy_position") is not None:   # displacement is from the start pose, before step 1
        xy = np.vstack([np.asarray(rec["initial_xy_position"], dtype=np.float64)[None, :2], xy])
    m["S3"] = s3_progress(rec["forward_velocity"], dt, xy=xy)
    m["fell"] = bool(not m["S1"]["passed"])
    m["pitch_roll_max_abs_rad"] = [float(np.nanmax(np.abs(rec["body_pitch"]))) if len(rec["body_pitch"]) else None,
                                   float(np.nanmax(np.abs(rec["body_roll"]))) if len(rec["body_roll"]) else None]
    pr = np.asarray(rec.get("pool_rate_mean", np.zeros((0, 0))))
    m["pool_rate_mean_hz"] = OrderedDict((str(n), float(pr[:, i].mean())) for i, n in enumerate(rec.get("pool_names", []))) if pr.size else OrderedDict()
    m["contacts_mean"] = OrderedDict((leg, float(np.asarray(rec["contacts"])[:, i].mean())) for i, leg in enumerate(LEG6)) if len(rec["contacts"]) else OrderedDict()
    return m


# ---- the trial ------------------------------------------------------------------

def run_trial(brain, body, coupling, condition: str, seed: int, seconds: float = SECONDS, proprio=None,
              build_dir: Path = BUILD, save: bool = True, video: bool = False, camera: str = VIDEO_CAMERA,
              render_every: int = RENDER_EVERY, verbose: bool = False, drive_types=DRIVE_TYPES) -> OrderedDict:
    """
    One trial: `seconds` of body time, the brain stepped 50 LIF steps per
    10 ms physics step with its state carried, from rest at t = 0. Records
    every step, scores S1-S3, writes build/openloop_<condition>_<seed>.npz
    (and .mp4/.gif when `video`), returns the metrics and paths.

    The brain object is shared across trials; only its state is per trial
    (state=None on the first window, then the returned _state). SCRAMBLED
    swaps the wiring for the trial and restores it after.
    """
    base, flags = parse_condition(condition)
    cond = condition_name(base, flags)
    if "PROPRIO" in flags and proprio is None:
        raise ValueError(f"{cond} needs a proprio object")
    use_proprio = "PROPRIO" in flags
    n_steps = int(round(seconds / PHYSICS_DT_S))
    lif_steps = lif_steps_per_physics_step(brain)
    pools = coupling_pools(coupling)
    pool_names = list(pools)
    mn_index = np.concatenate([pools[k] for k in pool_names]) if pool_names else np.zeros(0, np.int64)
    drive0 = base_drive(brain, base, drive_types=drive_types)

    reset_body(body)
    coupling.reset()
    if use_proprio and getattr(proprio, "reset", None) is not None:
        proprio.reset()
    joints = list(body.joints())
    st = body.state()
    # every joint the body reports (a superset of the driven ones), else the driven list
    ja = st.get("joint_angles")
    joint_names = [str(k) for k in ja] if isinstance(ja, dict) and ja else [str(j["name"]) for j in joints]
    row0 = state_row(st, joint_names)
    nj = len(joint_names)
    fs0 = getattr(coupling, "filter_state", None)
    filter_names = sorted(str(k) for k in fs0) if isinstance(fs0, dict) else []
    proprio_keys, proprio_rows = None, []

    rec = OrderedDict()
    rec["time"] = np.arange(1, n_steps + 1, dtype=np.float64) * PHYSICS_DT_S
    rec["joint_angles"] = np.full((n_steps, nj), np.nan)
    rec["joint_velocities"] = np.full((n_steps, nj), np.nan)
    rec["contacts"] = np.zeros((n_steps, 6))
    rec["body_height"] = np.full(n_steps, np.nan)
    rec["body_pitch"] = np.full(n_steps, np.nan)
    rec["body_roll"] = np.full(n_steps, np.nan)
    rec["xy_position"] = np.full((n_steps, 2), np.nan)
    rec["forward_velocity"] = np.full(n_steps, np.nan)
    rec["pool_rate_mean"] = np.zeros((n_steps, len(pool_names)))
    rec["mn_rates"] = np.zeros((n_steps, len(mn_index)), dtype=np.float32)
    rec["brain_total_hz"] = np.zeros(n_steps)
    rec["brain_spikes_per_sec"] = np.zeros(n_steps)
    rec["drive_neurons"] = np.zeros(n_steps, dtype=np.int64)
    rec["ctrl_norm"] = np.zeros((n_steps, len(filter_names)))
    rec["wall_s"] = np.zeros(n_steps)
    ctrl_names: list = []
    ctrl_rows: list = []

    writer = panel = None
    s2_joints = s2_joint_per_leg(joint_names)
    s2_cols = [joint_names.index(j) if j is not None else -1 for j in s2_joints.values()]
    if video:
        from body.render import LegPanel, VideoWriter
        ranges = joint_ranges(joints)
        try:  # the MEASURED joint ranges of the flybody model, when the inventory is present
            from body.proprioception import measured_ranges
            for n, r in measured_ranges().items():
                ranges.setdefault(str(n), (float(r[0]), float(r[1])))
        except Exception:
            pass
        panel = LegPanel(seconds, width=VIDEO_SIZE[0] // 2, height=VIDEO_SIZE[1],
                         y_ranges={leg: ranges.get(j, (-1.5, 1.5)) for leg, j in s2_joints.items()},
                         joint_label=S2_JOINT)
        writer = VideoWriter(Path(build_dir) / f"openloop_{cond}_{seed}", fps=1.0 / (PHYSICS_DT_S * render_every),
                             size=VIDEO_SIZE)

    t_start = time.time()
    state = None
    with wired(brain, base, seed):
        for k in range(n_steps):
            t0 = time.time()
            drive = dict(drive0)
            drive_p = proprio.drive(st) if use_proprio else {}
            drive.update(drive_p)
            out = brain.run(drive, lif_steps, record=pools, seed=seed, state=state)
            state = out["_state"]
            rates = OrderedDict((name, np.asarray(out[name], dtype=np.float64).ravel()) for name in pool_names)
            pool_hz = (coupling.pool_rates(out) if hasattr(coupling, "pool_rates")
                       else OrderedDict((n, float(rates[n].mean()) if rates[n].size else 0.0) for n in pool_names))
            ctrl = coupling.step(pool_hz, PHYSICS_DT_S)
            body.set_ctrl(ctrl)
            body.step(PHYSICS_DT_S)
            st = body.state()
            row = state_row(st, joint_names)
            rec["joint_angles"][k] = row["joint_angles"]
            rec["joint_velocities"][k] = row["joint_velocities"]
            rec["contacts"][k] = row["contacts"]
            rec["body_height"][k] = row["body_height"]
            rec["body_pitch"][k] = row["body_pitch"]
            rec["body_roll"][k] = row["body_roll"]
            rec["xy_position"][k] = row["xy_position"]
            rec["forward_velocity"][k] = row["forward_velocity"]
            if pool_names:
                rec["pool_rate_mean"][k] = [float(pool_hz[n]) for n in pool_names]
                rec["mn_rates"][k] = np.concatenate([rates[n] for n in pool_names])
            if filter_names:
                fs_now = coupling.filter_state
                rec["ctrl_norm"][k] = [float(fs_now.get(n, 0.0)) for n in filter_names]
            if use_proprio:
                if proprio_keys is None:
                    proprio_keys = list(drive_p)
                proprio_rows.append([float(drive_p.get(kk, 0.0)) for kk in proprio_keys])
            rec["brain_total_hz"][k] = float(out.get("_total_hz", np.nan))
            rec["brain_spikes_per_sec"][k] = float(out.get("_spikes_per_sec", np.nan))
            rec["drive_neurons"][k] = sum(len(kk) for kk in drive)
            if not ctrl_names:
                ctrl_names = [str(c) for c in ctrl]
            ctrl_rows.append([float(ctrl.get(c, 0.0)) for c in ctrl_names])
            if writer is not None and k % render_every == 0:
                frame = body.render(camera)
                ang = np.column_stack([rec["joint_angles"][: k + 1, c] if c >= 0 else np.full(k + 1, np.nan)
                                       for c in s2_cols])
                writer.add(frame, panel.draw(rec["time"][k], rec["time"][: k + 1], ang))
            rec["wall_s"][k] = time.time() - t0
            if verbose and (k + 1) % 50 == 0:
                print(f"  {cond} seed {seed}: {rec['time'][k]:.2f} s, height {row['body_height']:.4f}, "
                      f"pool mean {rec['pool_rate_mean'][k].mean() if pool_names else 0:.1f} Hz, "
                      f"{time.time() - t_start:.1f} s wall", flush=True)
    rec["ctrl"] = np.asarray(ctrl_rows, dtype=np.float64) if ctrl_rows else np.zeros((n_steps, 0))
    rec["ctrl_norm_names"] = np.array(filter_names, dtype=str)
    rec["proprio_rates"] = np.asarray(proprio_rows, dtype=np.float64) if proprio_rows else np.zeros((n_steps, 0))
    rec["proprio_group_first_index"] = np.array([kk[0] for kk in (proprio_keys or [])], dtype=np.int64)
    rec["proprio_group_size"] = np.array([len(kk) for kk in (proprio_keys or [])], dtype=np.int64)
    rec["joint_names"] = np.array(joint_names, dtype=str)
    rec["pool_names"] = np.array(pool_names, dtype=str)
    rec["ctrl_names"] = np.array(ctrl_names, dtype=str)
    rec["leg_names"] = np.array(LEG6, dtype=str)
    rec["mn_index"] = mn_index
    rec["initial_joint_angles"] = row0["joint_angles"]
    rec["initial_xy_position"] = row0["xy_position"]
    meta = OrderedDict()
    meta["stage"] = 2
    meta["condition"] = cond
    meta["base"] = base
    meta["flags"] = sorted(flags)
    meta["seed"] = int(seed)
    meta["seconds"] = float(seconds)
    meta["physics_dt_s"] = PHYSICS_DT_S
    meta["lif_steps_per_physics_step"] = lif_steps
    meta["n_steps"] = n_steps
    meta["initial_body_height"] = row0["body_height"]
    meta["initial_body_pitch"] = row0["body_pitch"]
    meta["initial_body_roll"] = row0["body_roll"]
    meta["drive"] = OrderedDict(types=list(drive_types), hz=DRIVE_HZ if base != "NODRIVE" else 0.0,
                                n_neurons=sum(len(kk) for kk in drive0))
    meta["proprio"] = use_proprio
    meta["brain_class"] = type(brain).__name__
    meta["body_class"] = type(body).__name__
    meta["coupling_class"] = type(coupling).__name__
    meta["coupling"] = _describe(coupling)       # the signs this trial ran with, when the coupling can say
    meta["body"] = _describe(body)
    meta["nodrive_note"] = NODRIVE_NOTE if base == "NODRIVE" else None
    meta["wall_seconds"] = round(time.time() - t_start, 2)
    meta["constants"] = CONSTANTS
    rec["meta"] = meta
    metrics = trial_metrics(rec)
    meta["metrics"] = metrics
    result = OrderedDict(condition=cond, seed=int(seed), metrics=metrics, meta=meta)
    if writer is not None:
        result["video"] = str(writer.close())
        result["video_format"] = writer.format
        result["video_frames"] = writer.n
    if save:
        result["npz"] = str(save_trial(rec, Path(build_dir) / f"openloop_{cond}_{seed}.npz"))
    if verbose:
        m = metrics
        print(f"{cond} seed {seed}: S1 {m['S1']['passed']} ({m['S1']['time_standing_s']:.2f} s standing), "
              f"S2 {m['S2']['passed']} ({m['S2']['legs_passing']}/6 legs), S3 {m['S3']['forward_cm']:+.3f} cm, "
              f"{meta['wall_seconds']} s wall", flush=True)
    return result


def _describe(obj):
    """obj.describe() as JSON-clean data, or None when the object has none (the test fakes)."""
    fn = getattr(obj, "describe", None)
    if fn is None:
        return None
    try:
        return json.loads(json.dumps(fn()))
    except (TypeError, ValueError):
        return None


def save_trial(rec: dict, path: Path) -> Path:
    """The recording to one compressed npz; meta (with metrics) as a JSON string under meta_json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = OrderedDict()
    for k, v in rec.items():
        if k == "meta":
            arrays["meta_json"] = np.array(json.dumps(v))
        else:
            arrays[k] = np.asarray(v)
    np.savez_compressed(path, **arrays)
    return path


def load_trial(path: Path) -> OrderedDict:
    """The recording back as arrays plus `meta` (dict); pickles are never allowed."""
    rec = OrderedDict()
    with np.load(Path(path), allow_pickle=False) as z:
        for k in z.files:
            rec[k] = z[k]
    rec["meta"] = json.loads(str(rec["meta_json"]))
    return rec


# ---- across trials --------------------------------------------------------------

def _se(x) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None


def summarise(results, seeds=SEEDS) -> OrderedDict:
    """
    The verdicts over a list of run_trial results (any subset of conditions
    and seeds). Deterministic: a pure function of the metrics, sorted by
    condition and seed. Stage 2's PASS needs DRIVE and SCRAMBLED; P1 is
    computed when DRIVE+PROPRIO is present next to DRIVE.
    """
    by = OrderedDict()
    for r in results:
        by.setdefault(r["condition"], OrderedDict())[int(r["seed"])] = r["metrics"]
    by = OrderedDict((c, OrderedDict(sorted(d.items()))) for c, d in sorted(by.items()))
    conds = OrderedDict()
    for c, d in by.items():
        ts = [d[s]["S1"]["time_standing_s"] for s in d]
        fwd = [d[s]["S3"]["forward_cm"] for s in d]
        conds[c] = OrderedDict([
            ("seeds", list(d)),
            ("S1_passed", [bool(d[s]["S1"]["passed"]) for s in d]),
            ("S1_seeds_passing", sum(bool(d[s]["S1"]["passed"]) for s in d)),
            ("S1_time_standing_s", ts),
            ("S1_time_standing_mean_s", float(np.mean(ts))), ("S1_time_standing_se_s", _se(ts)),
            ("S2_passed", [bool(d[s]["S2"]["passed"]) for s in d]),
            ("S2_seeds_passing", sum(bool(d[s]["S2"]["passed"]) for s in d)),
            ("S2_legs_passing", [int(d[s]["S2"]["legs_passing"]) for s in d]),
            ("S2_peak_hz_per_leg", OrderedDict((leg, [d[s]["S2"]["per_leg"][leg].get("peak_hz") for s in d]) for leg in LEG6)),
            ("S2_passed_bare", [bool(d[s]["S2"].get("passed_bare", False)) for s in d]),
            ("S2_seeds_passing_bare", sum(bool(d[s]["S2"].get("passed_bare", False)) for s in d)),
            ("S2_legs_passing_bare", [int(d[s]["S2"].get("legs_passing_bare", 0)) for s in d]),
            ("S3_forward_cm", fwd),
            ("S3_forward_mean_cm", float(np.mean(fwd))), ("S3_forward_se_cm", _se(fwd)),
            ("fell", [bool(d[s]["fell"]) for s in d]),
        ])
    v = OrderedDict()
    drive = by.get("DRIVE", {})
    scr = by.get("SCRAMBLED", {})
    v["S2"] = OrderedDict(drive_seeds_passing=sum(bool(drive[s]["S2"]["passed"]) for s in drive),
                          drive_seeds=len(drive), required=S2_MIN_DRIVE_SEEDS,
                          passed=bool(len(drive) and sum(bool(drive[s]["S2"]["passed"]) for s in drive) >= S2_MIN_DRIVE_SEEDS))
    v["S4"] = s4_control([scr[s]["S2"]["passed"] for s in scr])
    v["S2_bare"] = OrderedDict(
        reported=True, gating=False,
        drive_seeds_passing=sum(bool(drive[s]["S2"].get("passed_bare", False)) for s in drive),
        scrambled_seeds_passing=sum(bool(scr[s]["S2"].get("passed_bare", False)) for s in scr),
        note="the written rule's statistic (constants.s2_bare); the verdict uses the implemented statistic, whose "
             "departures from the written rule are listed under constants.deviations")
    v["S1"] = OrderedDict(reported=True, drive_seeds_standing=sum(bool(drive[s]["S1"]["passed"]) for s in drive))
    v["S3"] = OrderedDict(reported=True, drive_forward_mean_cm=float(np.mean([drive[s]["S3"]["forward_cm"] for s in drive])) if drive else None)
    v["evaluable"] = bool(drive and scr)
    sp = stage_pass([drive[s]["S2"]["passed"] for s in drive], v["S4"]) if v["evaluable"] else \
        OrderedDict(passed=False, reason="DRIVE and SCRAMBLED trials are both needed", rule="")
    v["PASS"] = bool(sp["passed"])
    v["rule"] = sp.get("rule", "")
    v["stage_pass"] = sp
    if "DRIVE+PROPRIO" in by and drive:
        v["P1"] = p1_proprioception([by["DRIVE+PROPRIO"][s]["S1"]["time_standing_s"] for s in by["DRIVE+PROPRIO"]],
                                    [drive[s]["S1"]["time_standing_s"] for s in drive])
    out = OrderedDict()
    out["stage"] = 2
    out["question"] = "with the stage-0 map turning motor neuron rates into torque, does the body stand, do the legs cycle, does it move?"
    out["PASS"] = v["PASS"]
    out["verdicts"] = v
    out["conditions"] = conds
    out["constants"] = CONSTANTS
    out["n_trials"] = int(sum(len(d) for d in by.values()))
    return out


def write_summary(summary: dict, path: Path = SUMMARY) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return path


def run_conditions(brain, body, coupling, conditions=CONDITIONS, seeds=SEEDS, seconds: float = SECONDS,
                   proprio=None, build_dir: Path = BUILD, video: bool = True, verbose: bool = True,
                   summary_path: Path | None = SUMMARY, drive_types=DRIVE_TYPES) -> OrderedDict:
    """Every (condition, seed) on one shared brain, then the summary (written when summary_path is given)."""
    results = []
    for cond in conditions:
        for seed in seeds:
            results.append(run_trial(brain, body, coupling, cond, seed, seconds=seconds, proprio=proprio,
                                     build_dir=build_dir, video=video, verbose=verbose, drive_types=drive_types))
    summary = summarise(results, seeds=seeds)
    summary["trials"] = [OrderedDict(condition=r["condition"], seed=r["seed"], npz=r.get("npz"),
                                     video=r.get("video"), metrics=r["metrics"]) for r in results]
    if summary_path is not None:
        write_summary(summary, summary_path)
    return summary


# ---- the real pieces (loaded lazily; the tests never touch them) -------------------

def free_ram_gb() -> float:
    if _rhythm is not None:
        return _rhythm.free_ram_gb()
    import ctypes  # pragma: no cover

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / 2 ** 30


def open_brain(device: str = "numpy", delay_ms: float = 1.8, syn_tau_ms: float | None = 5.0):
    """
    ONE brain, after the RAM rule (> 6 GB free). 'numpy' is flysim.FlyBrain;
    'bio' is cord.fast_brain.FlyBrainBio (delay_ms + syn_tau_ms);
    'cuda' or 'cpu' is the torch drop-in from flysim_gpu.open.
    """
    free = free_ram_gb()
    if free < MIN_FREE_RAM_GB:
        raise MemoryError(f"only {free:.1f} GB free; the rule is > {MIN_FREE_RAM_GB} GB before loading a brain")
    if str(FLYBRAIN_ROOT) not in sys.path:
        sys.path.insert(0, str(FLYBRAIN_ROOT))
    t0 = time.time()
    if device == "numpy":
        import flysim
        brain = flysim.FlyBrain(FLYBRAIN_ROOT / "build" / "graph.npz")
    elif device == "bio":
        from cord.fast_brain import FlyBrainBio
        brain = FlyBrainBio(FLYBRAIN_ROOT / "build" / "graph.npz", delay_ms=delay_ms, syn_tau_ms=syn_tau_ms)
    else:
        import flysim_gpu
        brain = flysim_gpu.open(device, graph_path=FLYBRAIN_ROOT / "build" / "graph.npz")
    print(f"free RAM {free:.1f} GB; {type(brain).__name__} loaded in {time.time() - t0:.1f} s: "
          f"{brain.n} neurons, {len(brain.indices):,} entries", flush=True)
    return brain


def open_body():
    """body.mujoco_body.MujocoBody (the flybody implementation of the body contract)."""
    try:
        from body import mujoco_body
    except ImportError as e:
        raise ImportError(f"body/mujoco_body.py is not available yet ({e}); the runner has only the test FakeBody")
    for name in ("MujocoBody", "Body", "make", "open"):
        obj = getattr(mujoco_body, name, None)
        if obj is not None:
            return obj()
    raise ImportError("body/mujoco_body.py has no MujocoBody, Body, make or open")


def open_coupling(body, K: float | None = None, signs_path=None, placeholder_signs: bool = False):
    """
    body.coupling.Coupling on the stage-0 map, this body's joints and the
    measured signs of build/sign_map.json (K default 1.0, its own). Without
    the sign map it raises body.signs.SignMapMissing rather than run on the
    +1 placeholders; `placeholder_signs=True` runs on them knowingly, and
    the coupling's record says so. Signs for actuators this body does not
    have are dropped and counted in the record.
    """
    from body import coupling as cp
    from body import signs as sg
    kw = {} if K is None else {"K": K}
    joints = list(body.joints())
    if placeholder_signs:
        signs, source = {}, "placeholder (+1 on every joint; placeholder_signs=True)"
    else:
        path = Path(signs_path) if signs_path is not None else sg.SIGN_MAP_PATH
        loaded = sg.load_signs(path)
        have = {j["actuator"] for j in joints}
        signs = OrderedDict((a, s) for a, s in loaded.items() if a in have)
        dropped = len(loaded) - len(signs)
        source = str(path) + (f" ({dropped} signs for actuators this body lacks dropped)" if dropped else "")
    return cp.Coupling(cp.MotorMap.load(), joints, signs=signs, signs_source=source, **kw)


def open_proprio(body):
    """body.proprioception.Proprioception from build/proprio_map.json and this body's joints (stage 3)."""
    from body import proprioception as pp
    return pp.Proprioception(pp.load_groups(), body.joints(), pp.measured_ranges())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="stage 2: the brain moves the body, open loop")
    ap.add_argument("--device", default="numpy", choices=("numpy", "bio", "cuda", "cpu"))
    ap.add_argument("--driver", nargs="+", default=list(DRIVE_TYPES), help="descending neuron types to drive")
    ap.add_argument("--delay-ms", type=float, default=1.8)
    ap.add_argument("--syn-tau-ms", type=float, default=5.0)
    ap.add_argument("--summary-out", type=Path, default=SUMMARY)
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                    help="DRIVE SCRAMBLED NODRIVE, or with +PROPRIO for the stage-3 loop")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--signs", type=Path, default=None, help="the measured sign map (default build/sign_map.json)")
    ap.add_argument("--placeholder-signs", action="store_true",
                    help="run on the +1 placeholder signs knowingly (the knee's is known to be inverted)")
    a = ap.parse_args(argv)
    body = open_body()
    coupling = open_coupling(body, signs_path=a.signs, placeholder_signs=a.placeholder_signs)
    print(f"coupling signs: {coupling.signs_source}; {len(coupling.signs)} measured, "
          f"{len(coupling.signs_unmeasured)} mapped joints on the placeholder", flush=True)
    proprio = open_proprio(body) if any("PROPRIO" in parse_condition(c)[1] for c in a.conditions) else None
    brain = open_brain(a.device, delay_ms=a.delay_ms, syn_tau_ms=a.syn_tau_ms) if a.device == "bio" else open_brain(a.device)
    summary = run_conditions(brain, body, coupling, conditions=a.conditions, seeds=a.seeds, seconds=a.seconds,
                             proprio=proprio, video=not a.no_video, summary_path=a.summary_out,
                             drive_types=tuple(a.driver))
    v = summary["verdicts"]
    print(f"\nPASS = {summary['PASS']}  S2 DRIVE {v['S2']['drive_seeds_passing']}/{v['S2']['drive_seeds']}  "
          f"S4 scrambled passing {v['S4']['scrambled_seeds_passing']}/{v['S4']['scrambled_seeds']}")
    for c, d in summary["conditions"].items():
        print(f"{c}: S1 standing {d['S1_time_standing_s']} s, S2 legs {d['S2_legs_passing']}, "
              f"S3 forward {[round(x, 3) for x in d['S3_forward_cm']]} cm, fell {d['fell']}")
    print(f"wrote {a.summary_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
