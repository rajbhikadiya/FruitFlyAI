"""
Stage 1: does the measured nerve cord produce a walking rhythm?

Why this stage exists. Stage 0 tied 381 leg motor neurons of the male CNS
connectome to legs, sides, joints and muscles. Before any of them is wired
to a physical body, the cheap question has to be asked of the wiring alone:
when the descending neurons chosen as the walking command (DNa01, DNa02;
see CHOSEN, drive) fire, do those motor neurons fire in the stepping band
of a walking fly (5-15 Hz), with left and right legs of a segment in
anti-phase, or do they fire in noise or not at all? A cord that answers
"noise" kills the project honestly here, for the price of eighteen
1.7-second simulations. The answer is about this LIF model of the cord
under this drive, not about the animal's cord.

Everything that could be tuned was fixed before the first run and is a
module constant below. Nothing is adjusted after a result. A failure is a
result and is written to build/cord_rhythm.json as one.

MEASURED (read, never edited):
  the wiring        flybrain/build/graph.npz: flybrain's build
                    (flybrain/build_graph.py) of the FlyEM male CNS v1.0
                    release, CSC weights, 165,122 neurons, 10,228,000
                    synaptic entries. What that build is (MODEL below, read
                    from build_graph.py and checked by a test): pairs with
                    fewer than 3 synapses dropped; weight = sign x synapse
                    count x 0.275 mV, one strength per synapse for the whole
                    CNS; sign from the predicted transmitter, acetylcholine
                    +1, GABA / glutamate / histamine -1, dopamine /
                    octopamine / serotonin / unclear / unknown 0 (no
                    neuromodulation at all); no gap junctions.
  the simulator     flysim.FlyBrain, leaky integrate-and-fire after Shiu et
                    al. 2024, one parameter set for every neuron: v_rest
                    -52 mV, v_thresh -45 mV, v_reset -52 mV, tau 20 ms,
                    refractory 2.2 ms, dt 0.2 ms; no delays, no adaptation,
                    no sensory feedback, stock gains (no calibration
                    applied). Shiu et al. set these parameters for the
                    FlyWire female brain (proboscis extension); nobody has
                    set them for a nerve cord.
  the populations   the leg motor neurons of build/motor_map.json (stage 0),
                    by leg x side and by joint x flexor/extensor; the
                    descending neurons by their MANC type string
  the VNC           every neuron whose superclass starts with "vnc_" or
                    contains "ascending" (22,743 neurons): intrinsic, motor,
                    sensory, efferent, endocrine and the ascending neurons,
                    whose somata and dendrites sit in the cord

CHOSEN (this file, before any data):
  drive             DNa01 + DNa02, both sides, 150 Hz Poisson each, 1.5 s
                    after a 0.2 s silent warm-up; nothing else driven. The
                    cell types are the flybrain roamer's forward-walking
                    mapping, taken as given by the protocol; the literature
                    reports both as steering descending neurons (Rayshubskiy
                    et al. 2025, eLife reviewed preprint 102230: DNa01
                    low-gain, DNa02 high-gain, turning velocity linear in
                    the right-left DNa02 difference), so a bilateral drive
                    of them is a choice, not a measured walking command.
                    150 Hz sits inside the rates the flybrain roamer's own
                    simulation produced on these cells under visual drive;
                    no measured DN firing rate was used.
  control wiring    SCRAMBLED: every synaptic entry whose postsynaptic neuron
                    is in the VNC gets its target permuted among all such
                    entries. Each presynaptic neuron keeps its out-degree
                    and its weights exactly; every VNC neuron keeps its
                    in-degree in entries; only who-talks-to-whom is lost.
                    Built once per seed, in memory, from the CSC arrays.
  M1 rhythm         2 ms bins of the population spike count of all leg motor
                    neurons over the 1.5 s drive window, mean-subtracted,
                    autocorrelation normalised to 1 at lag 0. The peak is the
                    highest strict local maximum at lags 68-200 ms (34-100
                    bins, 14.7-5 Hz: the lags whose frequency lies inside
                    5-15 Hz). It must exceed the 95th percentile of the same
                    statistic on 200 surrogates made by permuting the 2 ms
                    bins (a surrogate with no local maximum in the band
                    contributes its band maximum, which only makes the
                    threshold higher). No local maximum in the band is a fail.
  M2 left-right     per segment, cross-correlation of the left and right leg
                    motor populations over one M1 period P of that seed
                    (lags -ceil(P/2)..ceil(P/2)); the peak is the highest
                    strict local maximum of the cross-correlation among
                    those lags; phase = 360 x lag / P at the peak; pass if
                    the phase is within 120-240 degrees (|lag| >= P/3). A
                    cross-correlation with no peak in the window (monotone
                    across it) has no phase and is not evaluable (fail).
                    Undefined (fail) when M1 gives no period for that seed.
  M3 within-leg     the same statistic for flexor vs extensor pools of the
                    femur-tibia joint of each leg (coxa-trochanter reported
                    as a secondary joint). Reported, not part of PASS.
  M4 controls       SCRAMBLED fails M1 on at least 5 of 6 seeds; BASELINE
                    (no drive) fails M1 on all 6.
  PASS              M1 on at least 5 of 6 DRIVE seeds, M2 on at least two of
                    the three segments (a segment passes when it is anti-phase
                    on at least 5 of 6 DRIVE seeds), and M4.

Run:   py -m cord.rhythm            (loads ONE brain; needs 6 GB free RAM)
       py -m cord.rhythm --analyze  (re-derives json + png from the saved spikes)

Result (2026-09-13, first and only run of this protocol): FAIL. The numbers
and what they mean are in README.md, stage 1. The one addition after the
result is `dominant_peak`, a descriptive statistic marked post hoc in the
output; the verdict rule above was not touched.

Post-result corrections to the analysis code (2026-09-13, after a review
of the first result file; both are listed in CORRECTIONS and written to the
json; the simulations, the drive, the shuffle and the verdict rule are
unchanged, and PASS is False under the old and the new code):
  band edge         the first analysis rounded the short-lag edge of the
                    band to 33 bins = 15.15 Hz, outside 5-15 Hz as written;
                    band_lags() now takes the ceiling (34 bins). Every M1
                    pass / fail is the same under both; the reported peak
                    moved from the 33-bin lag to the 44-bin lag (11.4 Hz)
                    on 5 DRIVE seeds and to 43-44 bins on 3 SCRAMBLED
                    seeds. The 18 simulations were rerun after the
                    corrections and gave bit-identical spike arrays.
  phase peak        the first antiphase() took the argmax over -P//2..P//2
                    with no requirement that it be a peak, so a
                    cross-correlation that rises monotonically to the
                    window's edge was read as "anti-phase at 175 degrees".
                    9 of the 20 M3 femur-tibia passes were such edge values
                    (8 of them with the cross-correlation negative at every
                    lag). antiphase() now requires a strict local maximum
                    and reports the pair as not evaluable otherwise; the
                    old window argmax is kept in the output as
                    `window_argmax_lag_bins`. M2 was unaffected: all 36
                    DRIVE / SCRAMBLED segment-seed maxima were interior
                    peaks. M3 never gated PASS.
"""
import ctypes
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
MOTOR_MAP = BUILD / "motor_map.json"
SPIKES = BUILD / "cord_spikes.npz"
RESULT = BUILD / "cord_rhythm.json"
FIGURE = BUILD / "cord_rhythm.png"

# TODO: the simulator and the wiring come from the sibling checkout for now
# (read-only, sys.path insert); replace with a public download + local build.
from therealfly.data import FLYBRAIN_ROOT
GRAPH = FLYBRAIN_ROOT / "build" / "graph.npz"

# ---- preregistered constants (fixed before any data) ----------------------
DT_MS = 0.2
WARMUP_S = 0.2
DRIVE_S = 1.5
WARMUP_STEPS = int(round(WARMUP_S * 1000 / DT_MS))     # 1,000
DRIVE_STEPS = int(round(DRIVE_S * 1000 / DT_MS))       # 7,500
DRIVE_HZ = 150.0
DRIVE_TYPES = ("DNa01", "DNa02")
SANITY_TYPES = ("DNa01", "DNa02", "MDN", "DNp09")
SEEDS = tuple(range(6))
CONDITIONS = ("DRIVE", "BASELINE", "SCRAMBLED")
BIN_MS = 2.0
BIN_STEPS = int(round(BIN_MS / DT_MS))                 # 10
BAND_HZ = (5.0, 15.0)
N_SURROGATES = 200
SURROGATE_PERCENTILE = 95.0
ANTIPHASE_DEG = (120.0, 240.0)
M1_MIN_DRIVE_SEEDS = 5
M2_MIN_SEEDS_PER_SEGMENT = 5
M2_MIN_SEGMENTS = 2
M3_JOINT = "femur-tibia"
M3_SECONDARY_JOINT = "coxa-trochanter"
M3_MIN_SEEDS_PER_LEG = 5
M3_MIN_LEGS = 4          # reporting only; M3 does not gate PASS
M4_MIN_SCRAMBLED_FAILS = 5
MIN_FREE_RAM_GB = 6.0
LEGS = ("T1", "T2", "T3")
SIDES = ("L", "R")

CONSTANTS = OrderedDict([
    ("dt_ms", DT_MS), ("warmup_s", WARMUP_S), ("drive_s", DRIVE_S),
    ("warmup_steps", WARMUP_STEPS), ("drive_steps", DRIVE_STEPS),
    ("drive_hz", DRIVE_HZ), ("drive_types", list(DRIVE_TYPES)),
    ("drive_basis", "the flybrain roamer's forward-walking DN mapping and its simulated rates; "
                    "the literature reports DNa01/DNa02 as steering DNs (Rayshubskiy et al. 2025); "
                    "no measured DN rate was used"),
    ("sanity_types", list(SANITY_TYPES)), ("seeds", list(SEEDS)),
    ("conditions", list(CONDITIONS)), ("gains", "none (stock brain)"),
    ("bin_ms", BIN_MS), ("band_hz", list(BAND_HZ)),
    ("band_lags_bins", "ceil(1000/15/2) .. floor(1000/5/2) = 34 .. 100 (every lag inside 5-15 Hz)"),
    ("n_surrogates", N_SURROGATES), ("surrogate_percentile", SURROGATE_PERCENTILE),
    ("surrogate", "permutation of the 2 ms bins of the population count"),
    ("antiphase_deg", list(ANTIPHASE_DEG)),
    ("antiphase_peak", "highest strict local maximum of the cross-correlation at lags -ceil(P/2)..ceil(P/2); "
                       "no local maximum = not evaluable"),
    ("m1_min_drive_seeds", M1_MIN_DRIVE_SEEDS),
    ("m2_min_seeds_per_segment", M2_MIN_SEEDS_PER_SEGMENT), ("m2_min_segments", M2_MIN_SEGMENTS),
    ("m3_joint", M3_JOINT), ("m3_secondary_joint", M3_SECONDARY_JOINT),
    ("m3_min_seeds_per_leg", M3_MIN_SEEDS_PER_LEG), ("m3_min_legs", M3_MIN_LEGS),
    ("m4_min_scrambled_fails", M4_MIN_SCRAMBLED_FAILS),
    ("vnc_definition", "superclass startswith 'vnc_' or contains 'ascending'"),
])

# Post-result corrections to the analysis (see the module docstring). Written
# to the json so a reader of the result sees what changed after the data.
CORRECTIONS = OrderedDict([
    ("date", "2026-09-13"),
    ("band_edge", "short-lag edge of the 5-15 Hz band rounded to 33 bins (15.15 Hz) in the first analysis; "
                  "now ceil = 34 bins. No M1 pass/fail changed; reported peaks moved 33 -> 44 bins on 5 DRIVE "
                  "seeds and 33 -> 43-44 bins on 3 SCRAMBLED seeds."),
    ("rerun", "the 18 simulations were rerun end to end after the corrections (2026-09-13) and every recorded "
              "spike array was bit-identical to the first run's"),
    ("phase_peak", "antiphase() took the window argmax with no peak requirement in the first analysis; now the "
                   "peak must be a strict local maximum, else not evaluable. 9 of 20 M3 femur-tibia passes were "
                   "edge values; M2 unaffected (36/36 interior peaks); M3 never gated PASS."),
    ("what_did_not_change", "the 18 simulations, the drive, the shuffle, the seeds, the verdict rule, PASS = False"),
])

# MEASURED: what the model is, read from the code that built the graph
# (flybrain/build_graph.py) and the simulator (flysim.Params). Written to
# the json and checked against those files by tests/test_rhythm.py when the
# sibling checkout is present. None of it was chosen here; all of it is a
# reason a rhythm could be absent (or present) that has nothing to do with
# the measured connectivity.
MODEL = OrderedDict([
    ("graph_build", "flybrain/build_graph.py on the FlyEM male CNS v1.0 release (CC-BY 4.0)"),
    ("min_synapses_per_pair", 3),
    ("mv_per_synapse", 0.275),
    ("weight", "sign x synapse count x 0.275 mV, one strength per synapse for the whole CNS"),
    ("sign_by_transmitter", OrderedDict([
        ("acetylcholine", 1.0), ("gaba", -1.0), ("glutamate", -1.0), ("histamine", -1.0),
        ("dopamine", 0.0), ("octopamine", 0.0), ("serotonin", 0.0), ("unclear", 0.0), ("unknown", 0.0)])),
    ("neuromodulation", "none: monoamine synapses carry zero weight"),
    ("gap_junctions", "none"),
    ("lif_params_identical_for_every_neuron", OrderedDict([
        ("v_rest_mv", -52.0), ("v_thresh_mv", -45.0), ("v_reset_mv", -52.0),
        ("tau_m_ms", 20.0), ("refractory_ms", 2.2), ("dt_ms", 0.2)])),
    ("delays", "none"), ("adaptation", "none"), ("sensory_feedback", "none"),
    ("parameter_source", "Shiu et al. 2024 (Nature), set for the FlyWire female brain; never fitted to a nerve cord"),
])


# ---- the VNC and the scrambled wiring -------------------------------------

def vnc_mask(superclass) -> np.ndarray:
    """Boolean mask of the neurons counted as VNC for the shuffle (CHOSEN, see module doc)."""
    sc = np.asarray(superclass).astype(str)
    return np.array([s.startswith("vnc_") or ("ascending" in s) for s in sc], dtype=bool)


def scramble_vnc_targets(indices: np.ndarray, vnc: np.ndarray, seed: int) -> np.ndarray:
    """
    Degree-preserving shuffle of the CSC `indices` (postsynaptic targets).

    Entries whose target is in the VNC are permuted among themselves, so each
    presynaptic column keeps its number of entries and its weights (the data
    array is not touched), every VNC target keeps its number of incoming
    entries, and non-VNC targets are untouched. Duplicated (pre, post) pairs
    and self-synapses can appear; the simulator sums them, which is harmless.
    The rng is seeded with (seed, 1) so it is not the run's own stream.
    """
    idx = np.asarray(indices)
    pos = np.flatnonzero(vnc[idx])
    rng = np.random.default_rng([int(seed), 1])
    out = idx.copy()
    out[pos] = idx[pos][rng.permutation(len(pos))]
    return out


# ---- spike-train metrics --------------------------------------------------

def bin_counts(steps, n_steps: int, bin_steps: int = BIN_STEPS) -> np.ndarray:
    """Population spike count per bin over steps 0..n_steps-1 (steps outside are dropped)."""
    nb = n_steps // bin_steps
    s = np.asarray(steps, dtype=np.int64)
    s = s[(s >= 0) & (s < nb * bin_steps)]
    return np.bincount(s // bin_steps, minlength=nb).astype(np.float64)


def autocorr(x, max_lag: int):
    """Normalised autocorrelation r[0..max_lag] of the mean-subtracted series, or None if flat."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 0.0:
        return None
    full = np.correlate(x, x, mode="full")[len(x) - 1:]
    return full[: max_lag + 1] / denom


def crosscorr(a, b, max_lag: int):
    """c[tau + max_lag] = corr(a(t), b(t + tau)) for tau in -max_lag..max_lag, or None if either is flat."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if den <= 0.0:
        return None
    n = len(a)
    out = np.zeros(2 * max_lag + 1)
    for i, tau in enumerate(range(-max_lag, max_lag + 1)):
        if tau >= 0:
            out[i] = np.dot(a[: n - tau], b[tau:]) if tau < n else 0.0
        else:
            out[i] = np.dot(a[-tau:], b[: n + tau]) if -tau < n else 0.0
    return out / den


def band_lags(bin_ms: float = BIN_MS, band_hz=BAND_HZ):
    """
    (lo, hi) lag in bins whose frequencies lie inside the stepping band:
    15 Hz -> ceil(33.3) = 34 bins, 5 Hz -> floor(100) = 100 bins at 2 ms.
    The edges round inward so no lag in the band is faster than 15 Hz or
    slower than 5 Hz (post-result correction: the first analysis rounded
    33.3 down to 33 bins = 15.15 Hz).
    """
    lo = int(math.ceil(1000.0 / band_hz[1] / bin_ms - 1e-9))
    hi = int(math.floor(1000.0 / band_hz[0] / bin_ms + 1e-9))
    return lo, hi


def highest_local_max(r, lo: int, hi: int):
    """(lag, height) of the highest strict local maximum of r at lags lo..hi, or None."""
    best = None
    for k in range(max(lo, 1), min(hi, len(r) - 2) + 1):
        if r[k] > r[k - 1] and r[k] > r[k + 1]:
            if best is None or r[k] > best[1]:
                best = (k, float(r[k]))
    return best


def m1_rhythm(counts, seed: int = 0, bin_ms: float = BIN_MS, band_hz=BAND_HZ,
              n_surrogates: int = N_SURROGATES, percentile: float = SURROGATE_PERCENTILE) -> OrderedDict:
    """
    M1 on one binned population count series. The peak is the highest strict
    local maximum of the autocorrelation in the band; it passes when it
    exceeds the given percentile of the surrogate peaks. Surrogates permute
    the bins (rng seeded by (seed, 2)); one with no local maximum in the
    band contributes its band maximum, which can only raise the threshold.
    """
    counts = np.asarray(counts, dtype=np.float64)
    lo, hi = band_lags(bin_ms, band_hz)
    max_lag = hi + 1
    res = OrderedDict()
    res["n_spikes"] = int(counts.sum())
    res["n_bins"] = int(len(counts))
    res["band_lags_bins"] = [lo, hi]
    r = autocorr(counts, max_lag)
    if r is None or len(counts) < max_lag + 2:
        res.update(evaluable=False, passed=False, reason="population flat or silent",
                   peak_lag_bins=None, period_s=None, peak_hz=None, peak_height=None,
                   threshold=None, surrogate_peaks=None)
        return res
    peak = highest_local_max(r, lo, hi)
    rng = np.random.default_rng([int(seed), 2])
    surr = np.empty(n_surrogates)
    for i in range(n_surrogates):
        rs = autocorr(rng.permutation(counts), max_lag)
        lm = highest_local_max(rs, lo, hi)
        surr[i] = lm[1] if lm is not None else float(rs[lo: hi + 1].max())
    thr = float(np.percentile(surr, percentile))
    res["evaluable"] = True
    res["threshold"] = thr
    res["surrogate_peaks"] = OrderedDict(median=float(np.median(surr)), p95=thr, max=float(surr.max()))
    if peak is None:
        res.update(passed=False, reason="no local maximum of the autocorrelation in the band",
                   peak_lag_bins=None, period_s=None, peak_hz=None, peak_height=None,
                   band_max=float(r[lo: hi + 1].max()))
        return res
    k, h = peak
    res["peak_lag_bins"] = int(k)
    res["period_s"] = k * bin_ms / 1000.0
    res["peak_hz"] = 1000.0 / (k * bin_ms)
    res["peak_height"] = h
    res["passed"] = bool(h > thr)
    res["reason"] = "peak above threshold" if res["passed"] else "peak below the surrogate threshold"
    res["autocorr"] = [float(v) for v in r]
    return res


def antiphase(a_counts, b_counts, period_bins: int, bin_ms: float = BIN_MS,
              band_deg=ANTIPHASE_DEG) -> OrderedDict:
    """
    Phase of population b relative to a at the peak of their
    cross-correlation within one period P. 180 degrees is anti-phase; the
    pass band is band_deg.

    The candidate lags are -half..half with half = ceil(P/2): one period,
    plus one bin when P is odd so a peak at exactly P/2 is not split between
    two bins. The cross-correlation is computed one lag beyond each end so
    every candidate has two neighbours, and the peak is the highest strict
    local maximum among the candidates. A cross-correlation with no strict
    local maximum in the window is monotone across the period; that is not
    a phase, and the pair is reported as not evaluable. Not evaluable
    either if a population is silent.

    Post-result correction (2026-09-13): the first analysis took the argmax
    over -P//2..P//2 with no peak requirement. `window_argmax_lag_bins`
    keeps what that rule would have read, so the change is auditable.
    """
    P = int(period_bins)
    res = OrderedDict(period_bins=P)
    half = (P + 1) // 2
    old_L = P // 2
    if half < 1:
        res.update(evaluable=False, passed=False, reason="the period is degenerate",
                   lag_bins=None, lag_s=None, phase_deg=None, peak_value=None, zero_lag_value=None,
                   window_argmax_lag_bins=None)
        return res
    c = crosscorr(a_counts, b_counts, half + 1)
    if c is None:
        res.update(evaluable=False, passed=False, reason="a population is silent",
                   lag_bins=None, lag_s=None, phase_deg=None, peak_value=None, zero_lag_value=None,
                   window_argmax_lag_bins=None)
        return res
    centre = half + 1                                   # index of lag 0
    res["window_lags_bins"] = [-(half + 1), half + 1]   # computed
    res["candidate_lags_bins"] = [-half, half]          # where a peak may sit
    old = c[centre - old_L: centre + old_L + 1]
    res["window_argmax_lag_bins"] = int(np.argmax(old)) - old_L
    res["zero_lag_value"] = float(c[centre])
    best = None
    for tau in range(-half, half + 1):
        i = centre + tau
        if c[i] > c[i - 1] and c[i] > c[i + 1] and (best is None or c[i] > c[best]):
            best = i
    if best is None:
        res.update(evaluable=False, passed=False,
                   reason="no strict local maximum of the cross-correlation within one period (monotone across the window)",
                   lag_bins=None, lag_s=None, phase_deg=None, peak_value=None)
        res["crosscorr"] = [float(v) for v in c]
        return res
    tau = best - centre
    phase = (360.0 * tau / P) % 360.0
    res["evaluable"] = True
    res["lag_bins"] = int(tau)
    res["lag_s"] = tau * bin_ms / 1000.0
    res["phase_deg"] = float(phase)
    res["peak_value"] = float(c[best])
    res["peak_is_local_max"] = True
    res["peak_positive"] = bool(c[best] > 0.0)
    res["passed"] = bool(band_deg[0] <= phase <= band_deg[1])
    res["reason"] = "anti-phase" if res["passed"] else "not anti-phase"
    res["crosscorr"] = [float(v) for v in c]
    return res


# ---- populations from the stage-0 map -------------------------------------

def leg_groups(doc: dict) -> "OrderedDict[str, np.ndarray]":
    """
    Index arrays from build/motor_map.json: 'all' leg MNs, one per leg x side
    ('T1L'..'T3R'), and 'T1L/femur-tibia/flexor' style pools for the M3 joints.
    """
    legs = [e for e in doc["motor_neurons"] if e["class"] == "leg"]
    g = OrderedDict()
    g["all"] = [e["index"] for e in legs]
    for leg in LEGS:
        for side in SIDES:
            g[f"{leg}{side}"] = [e["index"] for e in legs if e["leg"] == leg and e["side"] == side]
    for joint in (M3_JOINT, M3_SECONDARY_JOINT):
        for leg in LEGS:
            for side in SIDES:
                for grp in ("flexor", "extensor"):
                    g[f"{leg}{side}/{joint}/{grp}"] = [
                        e["index"] for e in legs
                        if e["leg"] == leg and e["side"] == side and e["joint"] == joint and e["muscle_group"] == grp]
    return OrderedDict((k, np.array(sorted(v), dtype=np.int64)) for k, v in g.items())


def verdicts(per_seed: dict) -> OrderedDict:
    """
    The PASS rule applied to per-condition, per-seed metrics
    ({cond: {seed: {"m1": {...}, "m2": {seg: {...}}, "m3": {joint: {leg: {...}}}}}}).
    Pure function of the metrics so a test can feed it synthetic ones.
    """
    drive = per_seed["DRIVE"]
    v = OrderedDict()
    m1_pass = [s for s in sorted(drive) if drive[s]["m1"]["passed"]]
    v["m1"] = OrderedDict(drive_seeds_passing=len(m1_pass), seeds=m1_pass,
                          required=M1_MIN_DRIVE_SEEDS, passed=len(m1_pass) >= M1_MIN_DRIVE_SEEDS)
    segs = OrderedDict()
    for seg in LEGS:
        ok = [s for s in sorted(drive) if drive[s]["m2"][seg]["passed"]]
        ne = [s for s in sorted(drive) if not drive[s]["m2"][seg].get("evaluable", True)]
        segs[seg] = OrderedDict(seeds_passing=len(ok), seeds=ok, seeds_not_evaluable=len(ne),
                                passed=len(ok) >= M2_MIN_SEEDS_PER_SEGMENT)
    n_seg = sum(1 for seg in segs.values() if seg["passed"])
    v["m2"] = OrderedDict(segments=segs, segments_passing=n_seg, required=M2_MIN_SEGMENTS,
                          passed=n_seg >= M2_MIN_SEGMENTS)
    m3 = OrderedDict()
    for joint in (M3_JOINT, M3_SECONDARY_JOINT):
        legs_ = OrderedDict()
        for leg in LEGS:
            for side in SIDES:
                key = f"{leg}{side}"
                ok = [s for s in sorted(drive) if drive[s]["m3"][joint][key]["passed"]]
                ne = [s for s in sorted(drive) if not drive[s]["m3"][joint][key].get("evaluable", True)]
                legs_[key] = OrderedDict(seeds_passing=len(ok), seeds=ok, seeds_not_evaluable=len(ne),
                                         passed=len(ok) >= M3_MIN_SEEDS_PER_LEG)
        n_legs = sum(1 for x in legs_.values() if x["passed"])
        m3[joint] = OrderedDict(legs=legs_, legs_passing=n_legs, required=M3_MIN_LEGS, passed=n_legs >= M3_MIN_LEGS)
    v["m3"] = OrderedDict(joints=m3, primary=M3_JOINT, passed=m3[M3_JOINT]["passed"],
                          note="reported only; does not gate PASS")
    scr_fail = [s for s in sorted(per_seed["SCRAMBLED"]) if not per_seed["SCRAMBLED"][s]["m1"]["passed"]]
    base_fail = [s for s in sorted(per_seed["BASELINE"]) if not per_seed["BASELINE"][s]["m1"]["passed"]]
    v["m4"] = OrderedDict(scrambled_seeds_failing=len(scr_fail), scrambled_required=M4_MIN_SCRAMBLED_FAILS,
                          baseline_seeds_failing=len(base_fail), baseline_required=len(per_seed["BASELINE"]),
                          passed=(len(scr_fail) >= M4_MIN_SCRAMBLED_FAILS
                                  and len(base_fail) == len(per_seed["BASELINE"])))
    v["PASS"] = bool(v["m1"]["passed"] and v["m2"]["passed"] and v["m4"]["passed"])
    v["rule"] = ("M1 on >= 5/6 DRIVE seeds AND M2 anti-phase on >= 2/3 segments (>= 5/6 seeds each) "
                 "AND M4 (SCRAMBLED fails M1 on >= 5/6, BASELINE fails M1 on 6/6)")
    return v


# ---- the runner (loads ONE brain) -----------------------------------------

def free_ram_gb() -> float:
    """Available physical memory, from GlobalMemoryStatusEx (Windows), without any extra package."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise OSError("GlobalMemoryStatusEx failed")
    return st.ullAvailPhys / 2 ** 30


def load_brain():
    """One FlyBrain from the sibling checkout, only if the RAM rule allows it."""
    free = free_ram_gb()
    if free < MIN_FREE_RAM_GB:
        raise MemoryError(f"only {free:.1f} GB free; the rule is > {MIN_FREE_RAM_GB} GB before loading a brain")
    print(f"free RAM {free:.1f} GB, loading the brain", flush=True)
    if str(FLYBRAIN_ROOT) not in sys.path:
        sys.path.insert(0, str(FLYBRAIN_ROOT))
    import flysim  # noqa: E402  (read-only import from the sibling project; see TODO above)
    t0 = time.time()
    fb = flysim.FlyBrain(GRAPH)
    print(f"brain loaded in {time.time() - t0:.1f} s: {fb.n} neurons, {len(fb.indices):,} entries", flush=True)
    return fb


def dn_indices(fb, types=SANITY_TYPES) -> OrderedDict:
    out = OrderedDict()
    for t in types:
        out[t] = np.flatnonzero(fb.types == t).astype(np.int64)
        if len(out[t]) == 0:
            raise KeyError(f"no neuron of type {t!r} in the graph")
    return out


def extract_spikes(log, rec_mask: np.ndarray):
    """(steps, neurons) int32 arrays of every logged spike of a recorded neuron."""
    steps, neurons = [], []
    for s, fired in enumerate(log):
        if len(fired) == 0:
            continue
        f = fired[rec_mask[fired]]
        if len(f):
            steps.append(np.full(len(f), s, dtype=np.int32))
            neurons.append(f.astype(np.int32))
    if not steps:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    return np.concatenate(steps), np.concatenate(neurons)


def drive_dict(condition: str, drive_idx: np.ndarray) -> dict:
    """The external drive of a condition: nothing for BASELINE, else every driven cell at DRIVE_HZ."""
    return {} if condition == "BASELINE" else {tuple(int(i) for i in drive_idx): DRIVE_HZ}


def simulate(fb, condition: str, seed: int, drive_idx: np.ndarray, record: dict):
    """
    Warm-up (silent, from rest, seeded) then the drive window, chained by
    state: the two raw run dicts, warm-up first. The protocol's one
    simulation, kept apart from the bookkeeping so a later protocol can run
    it on another brain object and read the end state itself.
    """
    warm = fb.run({}, WARMUP_STEPS, record=record, seed=seed, spike_log=True)
    out = fb.run(drive_dict(condition, drive_idx), DRIVE_STEPS, record=record, state=warm["_state"], spike_log=True)
    return warm, out


def run_meta(condition: str, seed: int, warm: dict, out: dict, vnc: np.ndarray, record: dict,
             seconds: float) -> OrderedDict:
    """The per-run scalars written next to the spikes: what fired, where, how fast, and the DN rates."""
    fired = out["_fired"]
    meta = OrderedDict()
    meta["condition"] = condition
    meta["seed"] = int(seed)
    meta["seconds"] = round(seconds, 1)
    meta["warmup_spikes"] = int(sum(len(f) for f in warm["_spikes"]))
    meta["drive_window_spikes_per_s"] = float(out["_spikes_per_sec"])
    meta["neurons_fired"] = int(len(fired))
    meta["vnc_neurons_fired"] = int(vnc[fired].sum())
    meta["vnc_active_fraction"] = float(vnc[fired].sum() / vnc.sum())
    meta["brain_neurons_fired"] = int((~vnc[fired]).sum())
    meta["dn_rates_hz"] = OrderedDict((k, [float(x) for x in out[k]]) for k in record)
    return meta


def run_one(fb, condition: str, seed: int, drive_idx: np.ndarray, rec_mask: np.ndarray,
            record: dict, vnc: np.ndarray):
    """Warm-up (silent) then the drive window, from rest, chained by state; returns spikes + scalars."""
    t0 = time.time()
    warm, out = simulate(fb, condition, seed, drive_idx, record)
    steps, neurons = extract_spikes(warm["_spikes"] + out["_spikes"], rec_mask)
    meta = run_meta(condition, seed, warm, out, vnc, record, time.time() - t0)
    return steps, neurons, meta


def run_all(out_path: Path = SPIKES) -> Path:
    """The 18 runs, one brain, spikes of the recorded populations to build/cord_spikes.npz."""
    doc = json.loads(MOTOR_MAP.read_text(encoding="utf-8"))
    groups = leg_groups(doc)
    fb = load_brain()
    vnc = vnc_mask(fb.superclass)
    print(f"VNC neurons: {int(vnc.sum()):,}; VNC-targeted entries: {int(vnc[fb.indices].sum()):,}", flush=True)
    dns = dn_indices(fb)
    drive_idx = np.concatenate([dns[t] for t in DRIVE_TYPES])
    motor_idx = np.array([e["index"] for e in doc["motor_neurons"]], dtype=np.int64)
    rec_idx = np.unique(np.concatenate([motor_idx] + list(dns.values())))
    rec_mask = np.zeros(fb.n, dtype=bool)
    rec_mask[rec_idx] = True
    record = OrderedDict((t, dns[t]) for t in SANITY_TYPES)
    # soma side of each DN cell, for the sanity table (annotations, read-only)
    try:
        from therealfly.data import load_annotations
        ann = load_annotations().drop_duplicates("bodyId").set_index("bodyId")
        dn_sides = OrderedDict((t, [str(ann.loc[int(fb.bodies[i]), "somaSide"]) for i in dns[t]]) for t in dns)
    except Exception as e:  # the side is a label, not a result; never let it stop the run
        dn_sides = OrderedDict((t, ["?"] * len(dns[t])) for t in dns)
        print(f"DN sides unavailable: {e}", flush=True)

    arrays, metas = {}, []
    original = fb.indices
    try:
        for condition in CONDITIONS:
            for seed in SEEDS:
                if condition == "SCRAMBLED":
                    t0 = time.time()
                    fb.indices = scramble_vnc_targets(original, vnc, seed)
                    print(f"  scrambled wiring for seed {seed} in {time.time() - t0:.1f} s", flush=True)
                else:
                    fb.indices = original
                steps, neurons, meta = run_one(fb, condition, seed, drive_idx, rec_mask, record, vnc)
                arrays[f"{condition}__s{seed}__steps"] = steps
                arrays[f"{condition}__s{seed}__neurons"] = neurons
                metas.append(meta)
                leg_all = groups["all"]
                n_leg = int(np.isin(neurons, leg_all).sum())
                print(f"{condition:9s} seed {seed}: {meta['seconds']:5.1f} s  recorded spikes {len(steps):7d}  "
                      f"leg MN spikes {n_leg:6d}  VNC active {meta['vnc_active_fraction']:.4f}  "
                      f"DNa01 {np.mean(meta['dn_rates_hz']['DNa01']):.0f} Hz  DNa02 {np.mean(meta['dn_rates_hz']['DNa02']):.0f} Hz",
                      flush=True)
    finally:
        fb.indices = original
    arrays["recorded_indices"] = rec_idx.astype(np.int64)
    arrays["dn_json"] = np.array(json.dumps(OrderedDict(
        (t, OrderedDict(indices=[int(i) for i in dns[t]], bodyIds=[int(fb.bodies[i]) for i in dns[t]],
                        sides=dn_sides[t])) for t in dns)))
    arrays["meta_json"] = np.array(json.dumps(metas))
    arrays["graph_provenance_json"] = np.array(json.dumps(OrderedDict(
        graph=str(GRAPH), n_neurons=int(fb.n), n_entries=int(len(fb.indices)),
        n_vnc=int(vnc.sum()), n_vnc_targeted_entries=int(vnc[original].sum()))))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"wrote {out_path}", flush=True)
    return out_path


# ---- analysis (no brain) --------------------------------------------------

def window_spikes(steps, neurons):
    """Recorded spikes re-timed to the drive window (step 0 = drive onset); those outside it dropped."""
    steps = np.asarray(steps).astype(np.int64) - WARMUP_STEPS
    neurons = np.asarray(neurons).astype(np.int64)
    inwin = (steps >= 0) & (steps < DRIVE_STEPS)
    return steps[inwin], neurons[inwin]


def population_counts(steps, neurons, groups) -> OrderedDict:
    """The binned count series of every population of `groups` over the drive window."""
    counts = OrderedDict()
    for name, idx in groups.items():
        counts[name] = bin_counts(steps[np.isin(neurons, idx)], DRIVE_STEPS)
    return counts


def analyze_run(steps, neurons, seed: int, groups, meta: dict, dns: dict):
    """
    M1, M2, M3 and the reported numbers of one run, from its windowed spikes
    (`window_spikes`), its meta and the DN table; returns (metrics, counts).
    One function so that a later protocol scores its runs with exactly this
    code and not a copy of it.
    """
    counts = population_counts(steps, neurons, groups)
    r = OrderedDict()
    r["m1"] = m1_rhythm(counts["all"], seed=seed)
    period = r["m1"]["peak_lag_bins"]
    m1_ok = r["m1"]["passed"]
    r["m2"] = OrderedDict()
    for seg in LEGS:
        if period is None:
            r["m2"][seg] = OrderedDict(evaluable=False, passed=False, reason="no M1 period for this seed",
                                       phase_deg=None, lag_s=None)
        else:
            a = antiphase(counts[f"{seg}L"], counts[f"{seg}R"], period)
            a["passed"] = bool(a["passed"] and m1_ok)
            if not m1_ok and a["evaluable"]:
                a["reason"] += " (M1 failed for this seed, so the period is not a rhythm)"
            r["m2"][seg] = a
    r["m3"] = OrderedDict()
    for joint in (M3_JOINT, M3_SECONDARY_JOINT):
        r["m3"][joint] = OrderedDict()
        for leg in LEGS:
            for side in SIDES:
                key = f"{leg}{side}"
                fl, ex = counts[f"{key}/{joint}/flexor"], counts[f"{key}/{joint}/extensor"]
                if period is None:
                    a = OrderedDict(evaluable=False, passed=False, reason="no M1 period for this seed",
                                    phase_deg=None, lag_s=None)
                else:
                    a = antiphase(fl, ex, period)
                    a["passed"] = bool(a["passed"] and m1_ok)
                a["n_flexor"] = int(len(groups[f"{key}/{joint}/flexor"]))
                a["n_extensor"] = int(len(groups[f"{key}/{joint}/extensor"]))
                a["flexor_spikes"] = int(fl.sum())
                a["extensor_spikes"] = int(ex.sum())
                r["m3"][joint][key] = a
    # reported without prediction
    leg_neurons = neurons[np.isin(neurons, groups["all"])]
    rates = OrderedDict()
    for leg in LEGS:
        for side in SIDES:
            key = f"{leg}{side}"
            n = len(groups[key])
            rates[key] = float(counts[key].sum() / n / DRIVE_S)
    rates["all"] = float(counts["all"].sum() / len(groups["all"]) / DRIVE_S)
    r["mean_rate_hz_per_leg_mn"] = rates
    r["leg_mn_active"] = int(len(np.unique(leg_neurons)))
    r["leg_mn_total"] = int(len(groups["all"]))
    r["leg_mn_spikes"] = int(len(leg_neurons))
    m = meta
    r["vnc_active_fraction"] = m["vnc_active_fraction"]
    r["vnc_neurons_fired"] = m["vnc_neurons_fired"]
    r["brain_neurons_fired"] = m["brain_neurons_fired"]
    r["neurons_fired"] = m["neurons_fired"]
    r["drive_window_spikes_per_s"] = m["drive_window_spikes_per_s"]
    r["warmup_spikes"] = m["warmup_spikes"]
    r["seconds"] = m["seconds"]
    r["dn_rates_hz"] = OrderedDict()
    for t, rr in m["dn_rates_hz"].items():
        r["dn_rates_hz"][t] = OrderedDict(mean=float(np.mean(rr)),
                                          cells=[OrderedDict(bodyId=b, side=s, hz=float(h))
                                                 for b, s, h in zip(dns[t]["bodyIds"], dns[t]["sides"], rr)])
    # POST HOC, descriptive only, added after the first result was seen
    # (see README): the dominant autocorrelation peak at any lag, so a
    # band peak that is a harmonic of a faster oscillation is visible.
    # Not used by verdicts(); PASS is unchanged by it.
    r["post_hoc"] = dominant_peak(r["m1"])
    return r, counts


def analyze(spikes_path: Path = SPIKES, motor_map_path: Path = MOTOR_MAP) -> OrderedDict:
    """All metrics and verdicts from the saved spikes; deterministic given the file."""
    doc = json.loads(motor_map_path.read_text(encoding="utf-8"))
    groups = leg_groups(doc)
    z = np.load(spikes_path, allow_pickle=False)
    metas = {(m["condition"], m["seed"]): m for m in json.loads(str(z["meta_json"]))}
    dns = json.loads(str(z["dn_json"]))
    per_seed = OrderedDict()
    series = {}   # (cond, seed) -> {group: counts} for the figure
    for condition in CONDITIONS:
        per_seed[condition] = OrderedDict()
        for seed in SEEDS:
            steps, neurons = window_spikes(z[f"{condition}__s{seed}__steps"], z[f"{condition}__s{seed}__neurons"])
            r, counts = analyze_run(steps, neurons, seed, groups, metas[(condition, seed)], dns)
            series[(condition, seed)] = counts
            per_seed[condition][seed] = r

    v = verdicts(per_seed)
    out = OrderedDict()
    out["stage"] = 1
    out["question"] = ("when the walking descending neurons fire, do the leg motor neurons of this cord "
                       "fire in a walking rhythm, or in noise?")
    out["PASS"] = v["PASS"]
    out["verdicts"] = v
    out["constants"] = CONSTANTS
    out["post_result_corrections"] = CORRECTIONS
    out["model"] = MODEL
    out["provenance"] = OrderedDict(
        spikes=str(spikes_path), motor_map=str(motor_map_path),
        motor_map_provenance=doc["provenance"], graph=json.loads(str(z["graph_provenance_json"])),
        descending_neurons=dns,
        populations=OrderedDict((k, int(len(vv))) for k, vv in groups.items()))
    out["summary"] = summarize(per_seed)
    out["per_seed"] = OrderedDict((c, OrderedDict((str(s), r) for s, r in d.items())) for c, d in per_seed.items())
    out["_series"] = series  # stripped before writing; used by the figure
    return out


def dominant_peak(m1: dict, bin_ms: float = BIN_MS) -> OrderedDict:
    """
    POST HOC (after the first result; descriptive, never part of PASS): the
    highest strict local maximum of the autocorrelation at any lag from 1
    bin up to the band's upper edge, and whether the preregistered band peak
    sits at an integer multiple of it (a harmonic) within one bin.
    """
    out = OrderedDict(post_hoc=True, note="descriptive only; not part of the preregistered verdict")
    r = m1.get("autocorr")
    if not r:
        out.update(dominant_lag_bins=None, dominant_hz=None, dominant_height=None, band_peak_is_harmonic=None)
        return out
    r = np.asarray(r)
    lo, hi = m1["band_lags_bins"]
    peak = highest_local_max(r, 1, hi)
    if peak is None:
        out.update(dominant_lag_bins=None, dominant_hz=None, dominant_height=None, band_peak_is_harmonic=None)
        return out
    k, h = peak
    out["dominant_lag_bins"] = int(k)
    out["dominant_hz"] = 1000.0 / (k * bin_ms)
    out["dominant_height"] = float(h)
    kb = m1.get("peak_lag_bins")
    if kb is None:
        out["band_peak_is_harmonic"] = None
    else:
        ratio = kb / k
        out["band_peak_is_harmonic"] = bool(kb != k and abs(ratio - round(ratio)) * k <= 1.0)
        out["band_peak_over_dominant"] = float(ratio)
    return out


def summarize(per_seed) -> OrderedDict:
    """Condition-level means of the unpredicted numbers, plus the M1 peaks per seed."""
    s = OrderedDict()
    for cond, d in per_seed.items():
        c = OrderedDict()
        c["m1_peak_hz"] = [d[k]["m1"]["peak_hz"] for k in sorted(d)]
        c["m1_peak_height"] = [d[k]["m1"]["peak_height"] for k in sorted(d)]
        c["m1_threshold"] = [d[k]["m1"]["threshold"] for k in sorted(d)]
        c["m1_passed"] = [d[k]["m1"]["passed"] for k in sorted(d)]
        c["post_hoc_dominant_peak_hz"] = [d[k]["post_hoc"]["dominant_hz"] for k in sorted(d)]
        c["post_hoc_band_peak_is_harmonic"] = [d[k]["post_hoc"]["band_peak_is_harmonic"] for k in sorted(d)]
        c["m2_phase_deg"] = OrderedDict((seg, [d[k]["m2"][seg]["phase_deg"] for k in sorted(d)]) for seg in LEGS)
        c["m3_phase_deg"] = OrderedDict(
            (joint, OrderedDict((f"{leg}{side}", [d[k]["m3"][joint][f"{leg}{side}"]["phase_deg"] for k in sorted(d)])
                                for leg in LEGS for side in SIDES))
            for joint in (M3_JOINT, M3_SECONDARY_JOINT))
        keys = [f"{leg}{side}" for leg in LEGS for side in SIDES] + ["all"]
        c["mean_rate_hz_per_leg_mn"] = OrderedDict(
            (k, float(np.mean([d[x]["mean_rate_hz_per_leg_mn"][k] for x in d]))) for k in keys)
        c["leg_mn_active_mean"] = float(np.mean([d[x]["leg_mn_active"] for x in d]))
        c["leg_mn_active_per_seed"] = [d[x]["leg_mn_active"] for x in sorted(d)]
        c["vnc_active_fraction_mean"] = float(np.mean([d[x]["vnc_active_fraction"] for x in d]))
        c["dn_rates_hz_mean"] = OrderedDict(
            (t, float(np.mean([d[x]["dn_rates_hz"][t]["mean"] for x in d]))) for t in SANITY_TYPES)
        c["seconds_per_run_mean"] = float(np.mean([d[x]["seconds"] for x in d]))
        s[cond] = c
    return s


def write_result(res: OrderedDict, path: Path = RESULT) -> Path:
    slim = OrderedDict((k, v) for k, v in res.items() if not k.startswith("_"))
    path.write_text(json.dumps(slim, indent=1), encoding="utf-8")
    return path


def plot_leg_rates(ax, counts, populations, title: str, legend: bool = True, disp: int = 5) -> None:
    """One leg-side per line: the binned count series as Hz per motor neuron in `disp` x 2 ms display bins."""
    for leg in LEGS:
        for side in SIDES:
            key = f"{leg}{side}"
            c = counts[key]
            n = len(c) // disp * disp
            rate = c[:n].reshape(-1, disp).sum(1) / (disp * BIN_MS / 1000.0) / max(1, populations[key])
            t = (np.arange(len(rate)) * disp * BIN_MS + disp * BIN_MS / 2) / 1000.0
            ax.plot(t, rate, lw=0.9, label=key, ls="-" if side == "L" else "--")
    ax.set_title(title)
    ax.set_xlabel("s after drive onset")
    ax.set_ylabel("Hz per motor neuron")
    if legend:
        ax.legend(fontsize=7, ncol=3)


def plot_autocorr(ax, m1: dict, title: str) -> None:
    """The all-leg autocorrelation of one run with the band, the surrogate threshold and the M1 peak."""
    lo, hi = band_lags()
    r = m1.get("autocorr")
    if r is not None:
        lags = np.arange(len(r)) * BIN_MS
        ax.plot(lags, r, lw=1.0, color="k")
        ax.axvspan(lo * BIN_MS, hi * BIN_MS, color="tab:green", alpha=0.12, label="5-15 Hz band")
        if m1.get("threshold") is not None:
            ax.axhline(m1["threshold"], color="tab:red", ls=":", label=f"surrogate p95 = {m1['threshold']:.3f}")
        if m1.get("peak_lag_bins") is not None:
            ax.plot([m1["peak_lag_bins"] * BIN_MS], [m1["peak_height"]], "o", color="tab:red",
                    label=f"peak {m1['peak_hz']:.1f} Hz, h = {m1['peak_height']:.3f}")
        ax.set_ylim(-0.5, 1.05)
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, m1.get("reason", "not evaluable"), ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title)
    ax.set_xlabel("lag (ms)")


def plot_left_right(ax, d: dict, title: str) -> None:
    """The three left-vs-right cross-correlations of one run over its M1 period, with the anti-phase band."""
    for seg in LEGS:
        a = d["m2"][seg]
        if a.get("crosscorr"):
            L = (len(a["crosscorr"]) - 1) // 2
            lags = (np.arange(-L, L + 1)) * BIN_MS
            ph = "no peak" if a.get("phase_deg") is None else f"{a['phase_deg']:.0f} deg"
            ax.plot(lags, a["crosscorr"], lw=1.2, label=f"{seg}: {ph} {'PASS' if a['passed'] else 'fail'}")
    if d["m1"].get("peak_lag_bins"):
        P = d["m1"]["peak_lag_bins"] * BIN_MS
        ax.axvspan(-P / 2, -P / 3, color="tab:green", alpha=0.12)
        ax.axvspan(P / 3, P / 2, color="tab:green", alpha=0.12, label="anti-phase band")
    ax.set_title(title)
    ax.set_xlabel("lag of R relative to L (ms)")
    ax.legend(fontsize=7)


def figure(res: OrderedDict, path: Path = FIGURE, seed: int = 0) -> Path:
    """
    One seed of each condition: leg population rates over time, the all-leg
    autocorrelation with the band and the surrogate threshold, and the
    left-right cross-correlations per segment (DRIVE), plus the flexor vs
    extensor ones at the primary joint.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = res["_series"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for j, cond in enumerate(CONDITIONS):
        plot_leg_rates(axes[0, j], series[(cond, seed)], res["provenance"]["populations"],
                       f"{cond}, seed {seed}: leg MN rate per neuron", legend=(j == 0))
        m1 = res["per_seed"][cond][str(seed)]["m1"]
        plot_autocorr(axes[1, j], m1, f"{cond}: all-leg-MN autocorrelation (M1 {'PASS' if m1['passed'] else 'fail'})")
    # left-right cross-correlations, DRIVE seed
    d = res["per_seed"]["DRIVE"][str(seed)]
    plot_left_right(axes[2, 0], d, "DRIVE: left vs right, one period (M2)")
    ax = axes[2, 1]
    for leg in LEGS:
        for side in SIDES:
            key = f"{leg}{side}"
            a = d["m3"][M3_JOINT][key]
            if a.get("crosscorr"):
                L = (len(a["crosscorr"]) - 1) // 2
                lags = (np.arange(-L, L + 1)) * BIN_MS
                ph = "no peak" if a.get("phase_deg") is None else f"{a['phase_deg']:.0f} deg"
                ax.plot(lags, a["crosscorr"], lw=0.9, ls="-" if side == "L" else "--", label=f"{key}: {ph}")
    ax.set_title(f"DRIVE: flexor vs extensor, {M3_JOINT} (M3)")
    ax.set_xlabel("lag of extensor relative to flexor (ms)")
    ax.legend(fontsize=6, ncol=2)
    ax = axes[2, 2]
    ax.axis("off")
    v = res["verdicts"]
    lines = [f"PASS = {res['PASS']}",
             f"M1: {v['m1']['drive_seeds_passing']}/6 DRIVE seeds (need {M1_MIN_DRIVE_SEEDS})",
             "M2: " + ", ".join(f"{s} {x['seeds_passing']}/6" for s, x in v["m2"]["segments"].items())
             + f" -> {v['m2']['segments_passing']}/3 segments (need {M2_MIN_SEGMENTS})",
             f"M3 ({M3_JOINT}, reported): {v['m3']['joints'][M3_JOINT]['legs_passing']}/6 legs; "
             f"pairs not evaluable (silent pool or no peak): "
             f"{sum(x['seeds_not_evaluable'] for x in v['m3']['joints'][M3_JOINT]['legs'].values())}/36",
             f"M4: SCRAMBLED fails M1 {v['m4']['scrambled_seeds_failing']}/6, BASELINE fails {v['m4']['baseline_seeds_failing']}/6",
             "", "mean Hz per leg MN (all legs):"]
    for cond in CONDITIONS:
        s = res["summary"][cond]
        lines.append(f"  {cond}: {s['mean_rate_hz_per_leg_mn']['all']:.2f} Hz, "
                     f"{s['leg_mn_active_mean']:.0f}/381 active, VNC active {s['vnc_active_fraction_mean']:.3f}")
    lines.append("")
    lines.append("DN sanity (DRIVE): " + ", ".join(
        f"{t} {res['summary']['DRIVE']['dn_rates_hz_mean'][t]:.0f} Hz" for t in SANITY_TYPES))
    lines.append("")
    lines.append("post hoc, descriptive: dominant autocorr peak (Hz)")
    for cond in ("DRIVE", "SCRAMBLED"):
        dom = res["summary"][cond]["post_hoc_dominant_peak_hz"]
        lines.append(f"  {cond}: {[None if x is None else round(x, 1) for x in dom]}")
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=9, family="monospace", transform=ax.transAxes)
    fig.suptitle("therealfly stage 1: the cord under DNa01+DNa02 drive at 150 Hz (stock wiring, no gains)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def print_report(res: OrderedDict) -> None:
    v = res["verdicts"]
    print(f"\nPASS = {res['PASS']}")
    for cond in CONDITIONS:
        s = res["summary"][cond]
        print(f"{cond}: M1 peaks Hz {[None if x is None else round(x, 1) for x in s['m1_peak_hz']]} "
              f"heights {[None if x is None else round(x, 3) for x in s['m1_peak_height']]} "
              f"thresholds {[None if x is None else round(x, 3) for x in s['m1_threshold']]} passed {s['m1_passed']}")
        print(f"   rate Hz/leg MN {dict((k, round(x, 2)) for k, x in s['mean_rate_hz_per_leg_mn'].items())}")
        print(f"   leg MN active {s['leg_mn_active_per_seed']} / 381; VNC active fraction {s['vnc_active_fraction_mean']:.4f}; "
              f"DN Hz {dict((k, round(x, 1)) for k, x in s['dn_rates_hz_mean'].items())}")
        for seg in LEGS:
            print(f"   M2 {seg} phase deg {[None if x is None else round(x) for x in s['m2_phase_deg'][seg]]}")
        print(f"   post hoc dominant autocorr peak Hz {[None if x is None else round(x, 1) for x in s['post_hoc_dominant_peak_hz']]} "
              f"band peak is a harmonic of it {s['post_hoc_band_peak_is_harmonic']}")
    m3legs = v["m3"]["joints"][M3_JOINT]["legs"]
    print(f"M1 {v['m1']['drive_seeds_passing']}/6  M2 segments {v['m2']['segments_passing']}/3 "
          f"({ {k: x['seeds_passing'] for k, x in v['m2']['segments'].items()} })  "
          f"M3 {M3_JOINT} legs {v['m3']['joints'][M3_JOINT]['legs_passing']}/6 "
          f"(seeds passing { {k: x['seeds_passing'] for k, x in m3legs.items()} }, "
          f"not evaluable { {k: x['seeds_not_evaluable'] for k, x in m3legs.items()} })  "
          f"M4 scrambled fails {v['m4']['scrambled_seeds_failing']}/6 baseline fails {v['m4']['baseline_seeds_failing']}/6")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--analyze" not in argv:
        run_all()
    res = analyze()
    write_result(res)
    figure(res)
    print_report(res)
    print(f"wrote {RESULT} and {FIGURE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
