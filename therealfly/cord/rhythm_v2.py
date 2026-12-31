"""
Cord protocol v2: which measured property does the wiring need?

Why this file exists. v1 (cord/rhythm.py) ran the stock leaky integrate-
and-fire cord under DNa01 + DNa02 and found no walking rhythm: the leg motor
neurons oscillate, but so does a degree-preserving scramble of the cord, the
left and right legs never alternate, and a 45 Hz population oscillation
dominates every driven run. The stock simulator omits things fly neurons
measurably have. cord/PROTOCOL_V2.md, frozen before this file touched a
brain, names the ones that could be sourced (A, a 1.4 ms synaptic delay; C,
short-term depression f = 0.78 / 893 ms), drops the one that could not (B,
adaptation), and adds the literature's walking driver (D: DNg100, DNb08).
Each property is added ALONE to the stock model, so whatever changes is
attributable to it. This file runs that list and scores it with v1's own
metrics, imported and not re-implemented, so v1 is the stock baseline.

MEASURED and CHOSEN live in the protocol document; every number here is
copied from it with its status, and tests/test_rhythm_v2.py holds this file
to that document. Nothing is tuned after a result. A failure is a result.

What runs (protocol section 4, in this order, one brain on the GPU):
  G0        STOCK, DRIVE, seed 0, the port check: must reproduce v1's spikes
            bit for bit on v1's recorded neurons, or v2 does not start.
  A, C      DRIVE / SCRAMBLED / BASELINE x seeds 0-5 under DNa01 + DNa02.
  STOCK_D1, STOCK_D2      DRIVE / SCRAMBLED x seeds 0-5 under DNg100 / DNb08.
  P*_D1, P*_D2            the same on the best-scoring property (section 6).
Every run is v1's: 0.2 s silent warm-up, then 1.5 s at 150 Hz Poisson per
driven cell, from rest, chained by state (cord.rhythm.simulate). SCRAMBLED
uses cord.rhythm.scramble_vnc_targets with rng (seed, 1), so seed s has one
scrambled wiring across all blocks. Any single run over 60 s stops the
protocol and reports.

What is scored: M1-M4 and PASS from cord.rhythm (verbatim), per block. New
and reported only: M1d (the band peak is the dominant autocorrelation
peak), the dominant population frequency, the left-right zero-lag
correlation, DN saturation, and for C the presynaptic resource at the end
of the window. STRICT = PASS and M1d on >= 5/6 DRIVE seeds; section 8 of
the protocol says only STRICT counts as evidence.

Run:   py -m cord.rhythm_v2                 (ONE brain on cuda; > 6 GB free RAM)
       py -m cord.rhythm_v2 --brain numpy   (flysim.FlyBrain; STOCK blocks only:
                                             the properties live in the torch port)
       py -m cord.rhythm_v2 --analyze       (json + png from the saved spikes, no brain)
"""
import hashlib
import json
import sys
import time
from collections import OrderedDict, namedtuple
from pathlib import Path

import numpy as np

from cord import rhythm as rh
from cord.rhythm import (BUILD, DRIVE_HZ, DRIVE_STEPS, DRIVE_TYPES, DRIVE_S, GRAPH, LEGS, M3_JOINT,
                         MIN_FREE_RAM_GB, MOTOR_MAP, SANITY_TYPES, SEEDS, SIDES, WARMUP_STEPS)

ROOT = rh.ROOT
PROTOCOL = ROOT / "cord" / "PROTOCOL_V2.md"
PROTOCOL_COMMIT = "df4daef"
SPIKES = BUILD / "cord_v2_spikes.npz"
RESULT = BUILD / "cord_v2_rhythm.json"
FIGURE = BUILD / "cord_v2_rhythm.png"
LOG = BUILD / "cord_v2_run.log"
V1_SPIKES = rh.SPIKES          # read, never written
V1_RESULT = rh.RESULT          # read, never written
ANNOTATIONS = rh.FLYBRAIN_ROOT / "data" / "body-annotations.feather"

# ---- the protocol's constants (PROTOCOL_V2.md section 10) ---------------------
# A: MEASURED 1.3 +/- 0.2 ms PN spike to EPSP onset (Jeanne & Wilson 2015, Neuron
# 88:1014, Fig. 5C); CHOSEN rounded up to the 0.2 ms grid, one value for every synapse.
DELAY_MS = 1.4
DELAY_STEPS = int(round(DELAY_MS / rh.DT_MS))                  # 7
# C: MEASURED whole-EPSC resource-depletion fit at ORN -> PN (Nagel, Hong & Wilson
# 2015, Nat. Neurosci. 18:56, Fig. 1c); CHOSEN per presynaptic neuron, every synapse.
DEPRESS_F = 0.78
DEPRESS_TAU_MS = 893.0
# B: dropped (protocol 3.B): no measured tau_w or adaptation ratio for an adult central neuron.
PROPERTIES = ("A", "C")
MODELS = OrderedDict([
    ("STOCK", OrderedDict(delay_ms=0.0, depress=None)),
    ("A", OrderedDict(delay_ms=DELAY_MS, depress=None)),
    ("C", OrderedDict(delay_ms=0.0, depress=(DEPRESS_F, DEPRESS_TAU_MS))),
])
# D: CHOSEN after Pugliese et al. 2025 (bioRxiv 10.1101/2025.09.12.675944); v1's driver kept
# for the property blocks. Cell counts MEASURED in graph.npz (protocol section 3.D table).
DRIVERS = OrderedDict([("V1", tuple(DRIVE_TYPES)), ("D1", ("DNg100",)), ("D2", ("DNb08",))])
DN_TABLE = OrderedDict([   # type -> (graph indices, bodyIds), exact string match; a different graph fails here
    ("DNg100", ((36, 46), (10045, 10056))),
    ("DNb08", ((1910, 1941, 2047, 2386), (12044, 12075, 12189, 12550))),
    ("DNa01", ((406, 704), (10442, 10760))),
    ("DNa02", ((332, 130496), (10360, 523769))),
    ("MDN", ((706, 1196, 1240, 2194), (10763, 11288, 11332, 12348))),
    ("DNp09", ((725, 1087), (10783, 11177))),
])
RECORD_TYPES = tuple(SANITY_TYPES) + ("DNg100", "DNb08")       # v1's sanity set plus the D drivers
PROPERTY_CONDITIONS = ("DRIVE", "SCRAMBLED", "BASELINE")
DRIVER_CONDITIONS = ("DRIVE", "SCRAMBLED")
RUN_TIME_STOP_S = 60.0
STRICT_MIN_M1D_SEEDS = rh.M1_MIN_DRIVE_SEEDS                    # 5 of 6

V2_CONSTANTS = OrderedDict([
    ("protocol", f"cord/PROTOCOL_V2.md, frozen 2026-09-13 at commit {PROTOCOL_COMMIT}, before any v2 data"),
    ("delay_ms", DELAY_MS), ("delay_steps", DELAY_STEPS),
    ("delay_basis", "MEASURED 1.3 +/- 0.2 ms PN spike to EPSP onset (Jeanne & Wilson 2015, Neuron 88:1014, "
                    "Fig. 5C; < 1.5 ms Fisek & Wilson 2014); CHOSEN rounded up to the 0.2 ms grid, every synapse"),
    ("depress_f", DEPRESS_F), ("depress_tau_rec_ms", DEPRESS_TAU_MS),
    ("depress_basis", "MEASURED whole-EPSC resource-depletion fit at ORN->PN (Nagel, Hong & Wilson 2015, "
                      "Nat. Neurosci. 18:56, Fig. 1c); CHOSEN per presynaptic neuron, every synapse"),
    ("adaptation", "dropped: no measured tau_w / adaptation ratio for an adult Drosophila central neuron "
                   "was found (PROTOCOL_V2.md 3.B); not run"),
    ("drivers", OrderedDict((k, list(v)) for k, v in DRIVERS.items())),
    ("driver_cells", OrderedDict((t, len(DN_TABLE[t][0])) for t in ("DNa01", "DNa02", "DNg100", "DNb08"))),
    ("driver_basis", "D1/D2 CHOSEN after Pugliese et al. 2025 (DNg100, DNb08 drive 7-15 Hz leg motor rhythms "
                     "in four connectome rate models); rate 150 Hz kept from v1 for comparability"),
    ("drive_hz", DRIVE_HZ), ("warmup_steps", WARMUP_STEPS), ("drive_steps", DRIVE_STEPS),
    ("seeds", list(SEEDS)), ("scramble", "cord.rhythm.scramble_vnc_targets, rng (seed, 1), one wiring per seed"),
    ("record_types", list(RECORD_TYPES)),
    ("property_conditions", list(PROPERTY_CONDITIONS)), ("driver_conditions", list(DRIVER_CONDITIONS)),
    ("baseline_for_D", "STOCK: v1's BASELINE (silent 6/6, not rerun); P*: BASELINE_P* of the property block"),
    ("m1d", "band peak lag == highest strict local maximum of the autocorrelation at lags 1-100 bins "
            "(cord.rhythm.dominant_peak); reported, never gating"),
    ("strict", f"PASS and M1d on >= {STRICT_MIN_M1D_SEEDS}/6 DRIVE seeds; reported next to PASS; "
               "the only outcome counted as evidence (protocol section 8)"),
    ("p_star_rule", "lexicographic max of (PASS, SCRAMBLED seeds failing M1, M2 segments passing, "
                    "DRIVE seeds passing M1) over A and C; tie -> A; decided in code before D on P* runs"),
    ("gate_g0", "STOCK DRIVE seed 0 on the GPU reproduces build/cord_spikes.npz DRIVE__s0 bit for bit "
                "on v1's recorded neurons; otherwise v2 does not start"),
    ("run_time_stop_s", RUN_TIME_STOP_S), ("min_free_ram_gb", MIN_FREE_RAM_GB),
    ("runs", OrderedDict(G0=1, A=18, C=18, STOCK_D=24, PSTAR_D=24, total=85)),
])

Block = namedtuple("Block", "key model driver conditions seeds baseline_from")


def blocks(p_star=None) -> OrderedDict:
    """
    The run list of PROTOCOL_V2.md section 4 in run order. The P* blocks
    exist only once P* is known (after the A and C blocks), which is why the
    argument exists: the grid before the decision has 61 runs, after it 85.
    """
    b = OrderedDict()
    b["G0"] = Block("G0", "STOCK", "V1", ("DRIVE",), (0,), None)
    for P in PROPERTIES:
        b[P] = Block(P, P, "V1", PROPERTY_CONDITIONS, tuple(SEEDS), P)
    for D in ("D1", "D2"):
        b[f"STOCK_{D}"] = Block(f"STOCK_{D}", "STOCK", D, DRIVER_CONDITIONS, tuple(SEEDS), "v1")
    if p_star is not None:
        if p_star not in PROPERTIES:
            raise ValueError(f"P* must be one of {PROPERTIES}, not {p_star!r}")
        for D in ("D1", "D2"):
            b[f"{p_star}_{D}"] = Block(f"{p_star}_{D}", p_star, D, DRIVER_CONDITIONS, tuple(SEEDS), p_star)
    return b


def run_list(p_star=None):
    """Every (block, condition, seed) of the grid, in the order it is run."""
    return [(b.key, c, s) for b in blocks(p_star).values() for c in b.conditions for s in b.seeds]


def verdict_blocks(p_star=None):
    """The blocks that get a PASS / STRICT verdict (G0 is a gate, not a result)."""
    return [k for k in blocks(p_star) if k != "G0"]


# ---- the rules of section 6 -----------------------------------------------------

def score(v: dict):
    """The P* score tuple of a block's verdicts: (PASS, M4 scrambled fails, M2 segments, M1 seeds)."""
    return (bool(v["PASS"]), int(v["m4"]["scrambled_seeds_failing"]),
            int(v["m2"]["segments_passing"]), int(v["m1"]["drive_seeds_passing"]))


def best_property(verdicts_by_property: dict) -> OrderedDict:
    """
    P*: the lexicographic maximum of the score tuples over the properties in
    PROPERTIES order; a tie goes to the first listed (A). max() on a list of
    (score, -position) pairs does exactly that.
    """
    scores = OrderedDict((P, score(verdicts_by_property[P])) for P in PROPERTIES if P in verdicts_by_property)
    if not scores:
        raise ValueError("no property block to choose P* from")
    best = max(scores, key=lambda P: (scores[P], -PROPERTIES.index(P)))
    return OrderedDict(property=best, score=list(scores[best]),
                       scores=OrderedDict((P, list(s)) for P, s in scores.items()),
                       rule=V2_CONSTANTS["p_star_rule"])


def m1_dominance(m1: dict) -> OrderedDict:
    """
    M1d: is the preregistered band peak the dominant autocorrelation peak
    (lags 1-100 bins)? v1's post-hoc `dominant_peak`, preregistered here as a
    report. None when M1 gave no peak (then there is nothing to be dominant).
    """
    dp = rh.dominant_peak(m1)
    kb, kd = m1.get("peak_lag_bins"), dp.get("dominant_lag_bins")
    out = OrderedDict(preregistered=True,
                      note="PROTOCOL_V2.md section 5: reported, never gating; STRICT counts it, PASS does not")
    out["band_peak_lag_bins"] = kb
    out["dominant_lag_bins"] = kd
    out["dominant_hz"] = dp.get("dominant_hz")
    out["dominant_height"] = dp.get("dominant_height")
    out["band_peak_is_dominant"] = None if (kb is None or kd is None) else bool(kb == kd)
    out["band_peak_is_harmonic"] = dp.get("band_peak_is_harmonic")
    return out


def strict(v: dict, drive_runs: dict) -> OrderedDict:
    """STRICT = PASS and M1d true on >= 5/6 DRIVE seeds; drive_runs is {seed: metrics with 'm1d'}."""
    ok = [s for s in sorted(drive_runs) if drive_runs[s]["m1d"]["band_peak_is_dominant"] is True]
    return OrderedDict(m1d_drive_seeds_passing=len(ok), seeds=ok, required=STRICT_MIN_M1D_SEEDS,
                       m1d_passed=len(ok) >= STRICT_MIN_M1D_SEEDS,
                       STRICT=bool(v["PASS"] and len(ok) >= STRICT_MIN_M1D_SEEDS),
                       rule=V2_CONSTANTS["strict"])


# ---- the gate ---------------------------------------------------------------------

def compare_gate(steps, neurons, ref_steps, ref_neurons, n_neurons: int) -> OrderedDict:
    """
    G0 as a pure function: the run's (steps, neurons) against the reference
    arrays, bit for bit. On a mismatch, where the two first part company (the
    earliest step at which either has a spike the other lacks) and how much
    agreed before it, so a port defect and a late rounding flip read apart.
    """
    steps, neurons = np.asarray(steps, dtype=np.int64), np.asarray(neurons, dtype=np.int64)
    ref_steps, ref_neurons = np.asarray(ref_steps, dtype=np.int64), np.asarray(ref_neurons, dtype=np.int64)
    same = bool(np.array_equal(steps, ref_steps) and np.array_equal(neurons, ref_neurons))
    out = OrderedDict(passed=same, n_run_spikes=int(len(steps)), n_reference_spikes=int(len(ref_steps)))
    if same:
        out["first_divergent_step"] = None
        return out
    a = np.sort(steps * n_neurons + neurons)
    b = np.sort(ref_steps * n_neurons + ref_neurons)
    only_a = np.setdiff1d(a, b, assume_unique=False)
    only_b = np.setdiff1d(b, a, assume_unique=False)
    first = min([int(x[0] // n_neurons) for x in (only_a, only_b) if len(x)], default=None)
    out["first_divergent_step"] = first
    out["first_divergent_ms_after_warmup_start"] = None if first is None else first * rh.DT_MS
    out["spikes_only_in_run"] = int(len(only_a))
    out["spikes_only_in_reference"] = int(len(only_b))
    out["spikes_in_both"] = int(len(np.intersect1d(a, b)))
    if first is not None:
        out["identical_spikes_before_divergence"] = int((b < first * n_neurons).sum())
    return out


# ---- the brain --------------------------------------------------------------------

class _NumpyStockBrain:
    """
    flysim.FlyBrain behind the switch interface, off only: the ground-truth
    simulator can run the STOCK blocks (G0, D on STOCK) but has no delay and
    no depression, so a property block asked of it is a ValueError, never a
    silent stock run.
    """

    def __init__(self, graph_path=GRAPH):
        if str(rh.FLYBRAIN_ROOT) not in sys.path:
            sys.path.append(str(rh.FLYBRAIN_ROOT))
        import flysim  # noqa: E402  (read-only import from the sibling checkout)
        self._fb = flysim.FlyBrain(graph_path)
        self.device = "numpy"
        self._delay_ms, self._depress = 0.0, None

    def __getattr__(self, name):
        return getattr(self._fb, name)

    @property
    def indices(self):
        return self._fb.indices

    @indices.setter
    def indices(self, value):
        self._fb.indices = value

    @property
    def delay_ms(self):
        return self._delay_ms

    @delay_ms.setter
    def delay_ms(self, value):
        if value:
            raise ValueError("the numpy simulator has no delay; run the property blocks on the torch port")
        self._delay_ms = 0.0

    @property
    def depress(self):
        return self._depress

    @depress.setter
    def depress(self, value):
        if value:
            raise ValueError("the numpy simulator has no depression; run the property blocks on the torch port")
        self._depress = None

    def props(self):
        return OrderedDict(delay=OrderedDict(on=False), adapt=OrderedDict(on=False), depress=OrderedDict(on=False))

    def run(self, *a, **kw):
        return self._fb.run(*a, **kw)


def open_brain(kind: str = "cuda"):
    """
    ONE brain for the process, after the RAM rule. 'cuda' / 'cpu' give
    cord.brain_props.FlyBrainProps on that torch device (imported here, not
    at module import, so --analyze and the tests need no torch); 'numpy'
    gives the stock flysim.FlyBrain, STOCK blocks only.
    """
    free = rh.free_ram_gb()
    if free < MIN_FREE_RAM_GB:
        raise MemoryError(f"only {free:.1f} GB free; the rule is > {MIN_FREE_RAM_GB} GB before loading a brain")
    t0 = time.time()
    if kind == "numpy":
        fb = _NumpyStockBrain()
    elif kind in ("cuda", "cpu"):
        from cord.brain_props import FlyBrainProps
        fb = FlyBrainProps(device=kind)
    else:
        raise ValueError(f"--brain must be cuda, cpu or numpy, not {kind!r}")
    print(f"free RAM {free:.1f} GB; brain loaded on {kind} in {time.time() - t0:.1f} s: "
          f"{fb.n} neurons, {len(fb.indices):,} entries", flush=True)
    return fb


def set_model(fb, model: str) -> OrderedDict:
    """Switch the brain to one row of MODELS (one property at a time, never two) and return what it says it is."""
    m = MODELS[model]
    fb.delay_ms = m["delay_ms"]
    fb.depress = m["depress"]
    props = fb.props() if hasattr(fb, "props") else OrderedDict(
        delay=OrderedDict(on=bool(m["delay_ms"]), delay_ms=m["delay_ms"]),
        depress=OrderedDict(on=m["depress"] is not None, f=None if m["depress"] is None else m["depress"][0],
                            tau_rec_ms=None if m["depress"] is None else m["depress"][1]))
    return OrderedDict(model=model, switches=OrderedDict(delay_ms=m["delay_ms"], depress=m["depress"]),
                       props=json.loads(json.dumps(props)))


def check_dn_table(fb) -> OrderedDict:
    """
    The driven and recorded DN cells, MEASURED in graph.npz (protocol 3.D):
    the type strings, their graph indices and bodyIds must be the table's, or
    this is not the graph the protocol was written on and nothing runs.
    """
    dns = OrderedDict()
    for t, (idx, bodies) in DN_TABLE.items():
        found = np.flatnonzero(fb.types == t).astype(np.int64)
        if found.tolist() != list(idx):
            raise KeyError(f"{t}: graph indices {found.tolist()} are not the protocol's {list(idx)}")
        got_bodies = [int(fb.bodies[i]) for i in found]
        if got_bodies != list(bodies):
            raise KeyError(f"{t}: bodyIds {got_bodies} are not the protocol's {list(bodies)}")
        dns[t] = found
    return dns


def dn_sides(fb, dns: dict) -> OrderedDict:
    """Soma side per DN cell from the annotation table (read-only); '?' if unavailable: a label, not a result."""
    try:
        from therealfly.data import load_annotations
        ann = load_annotations().drop_duplicates("bodyId").set_index("bodyId")
        return OrderedDict((t, [str(ann.loc[int(fb.bodies[i]), "somaSide"]) for i in dns[t]]) for t in dns)
    except Exception as e:  # never let a label stop the run
        print(f"DN sides unavailable: {e}", flush=True)
        return OrderedDict((t, ["?"] * len(dns[t])) for t in dns)


def md5_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class _Log:
    """Print and append to the run log, so the human's `build/cord_v2_run.log` is the terminal's record."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(f"\n==== cord protocol v2, {time.strftime('%Y-%m-%dT%H:%M:%S')} ====\n")

    def __call__(self, line: str):
        print(line, flush=True)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


class ProtocolStop(RuntimeError):
    """The protocol stopped itself (G0 failed, or a run exceeded the budget); what was run is on disk."""


# ---- the runner (ONE brain) ---------------------------------------------------------

def run_all(open_brain_fn=None, out_path: Path = SPIKES, gate_reference: Path = V1_SPIKES,
            motor_map_path: Path = MOTOR_MAP, log_path=LOG, clock=time.time, brain_kind: str = "cuda",
            gate_only: bool = False) -> Path:
    """
    The 85 runs of section 4 in order, one brain, spikes of the recorded
    populations to `out_path`. G0 first: a mismatch writes the gate result and
    stops. P* is decided by `best_property` from the A and C blocks (scored in
    process with cord.rhythm.analyze_run) before D on P* starts. A run over
    RUN_TIME_STOP_S seconds stops the protocol after writing what exists.
    `open_brain_fn` and `clock` are injectable so the tests run the whole
    grid on a fake brain and a fake clock without torch.
    """
    log = _Log(log_path)
    doc = json.loads(Path(motor_map_path).read_text(encoding="utf-8"))
    groups = rh.leg_groups(doc)
    fb = (open_brain_fn or (lambda: open_brain(brain_kind)))()
    vnc = rh.vnc_mask(fb.superclass)
    log(f"VNC neurons: {int(vnc.sum()):,}; VNC-targeted entries: {int(vnc[fb.indices].sum()):,}")
    dns = check_dn_table(fb)
    sides = dn_sides(fb, dns)
    motor_idx = np.array([e["index"] for e in doc["motor_neurons"]], dtype=np.int64)
    rec_idx = np.unique(np.concatenate([motor_idx] + [dns[t] for t in RECORD_TYPES]))
    rec_mask = np.zeros(fb.n, dtype=bool)
    rec_mask[rec_idx] = True
    record = OrderedDict((t, dns[t]) for t in RECORD_TYPES)
    dn_json = OrderedDict((t, OrderedDict(indices=[int(i) for i in dns[t]], bodyIds=[int(fb.bodies[i]) for i in dns[t]],
                                          sides=sides[t])) for t in RECORD_TYPES)
    ref = np.load(gate_reference, allow_pickle=False)
    v1_rec_mask = np.zeros(fb.n, dtype=bool)
    v1_rec_mask[ref["recorded_indices"].astype(np.int64)] = True
    ref_steps, ref_neurons = ref["DRIVE__s0__steps"], ref["DRIVE__s0__neurons"]

    arrays, metas, order = OrderedDict(), [], []
    scrambled, scramble_prov = {}, OrderedDict()
    original = fb.indices
    wired = "original"
    gate = None
    p_star = None
    stop = OrderedDict(stopped=False, reason=None, after_run=None)
    metrics = OrderedDict()   # block -> condition -> seed -> analyze_run metrics (for P*)

    def rewire(seed):
        """The seed's scrambled wiring, built once and reused in every block; None restores the original."""
        nonlocal wired
        t0 = clock()
        if seed is None:
            if wired != "original":
                fb.indices = original
                wired = "original"
        else:
            if seed not in scrambled:
                scrambled[seed] = rh.scramble_vnc_targets(original, vnc, seed)
                scramble_prov[str(seed)] = OrderedDict(
                    rng=[int(seed), 1], n_entries_permuted=int(vnc[np.asarray(original)].sum()),
                    n_entries_changed=int((scrambled[seed] != np.asarray(original)).sum()),
                    md5=hashlib.md5(np.ascontiguousarray(scrambled[seed]).tobytes()).hexdigest(), blocks=[])
            if wired != seed:
                fb.indices = scrambled[seed]
                wired = seed
        if hasattr(fb, "push_weights"):
            fb.push_weights()      # the device operator, rebuilt now and not inside the timed run
        return clock() - t0

    def save(final: bool):
        arrays["recorded_indices"] = rec_idx.astype(np.int64)
        arrays["dn_json"] = np.array(json.dumps(dn_json))
        arrays["meta_json"] = np.array(json.dumps(metas))
        arrays["run_order_json"] = np.array(json.dumps(order))
        arrays["scramble_json"] = np.array(json.dumps(scramble_prov))
        arrays["gate_json"] = np.array(json.dumps(gate))
        arrays["p_star_json"] = np.array(json.dumps(p_star))
        arrays["stop_json"] = np.array(json.dumps(stop))
        arrays["protocol_json"] = np.array(json.dumps(OrderedDict(
            path=str(PROTOCOL), md5=md5_file(PROTOCOL) if PROTOCOL.exists() else None, frozen_commit=PROTOCOL_COMMIT)))
        arrays["graph_provenance_json"] = np.array(json.dumps(OrderedDict(
            graph=str(GRAPH), graph_md5=md5_file(GRAPH) if Path(GRAPH).exists() else None,
            annotations=str(ANNOTATIONS), annotations_md5=md5_file(ANNOTATIONS) if ANNOTATIONS.exists() else None,
            n_neurons=int(fb.n), n_entries=int(len(original)), n_vnc=int(vnc.sum()),
            n_vnc_targeted_entries=int(vnc[np.asarray(original)].sum()),
            brain=f"{type(fb).__module__}.{type(fb).__name__}", device=str(getattr(fb, "device", "numpy")),
            torch=getattr(sys.modules.get("torch"), "__version__", None), complete=final)))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **arrays)
        log(f"wrote {out_path} ({'complete' if final else 'partial'}, {len(metas)} runs)")

    def one(block: Block, condition: str, seed: int):
        """One run: model set, wiring set, v1's simulate, spikes + meta + the v2 extras."""
        model = set_model(fb, block.model)
        rewire_s = rewire(seed if condition == "SCRAMBLED" else None)
        if condition == "SCRAMBLED" and block.key not in scramble_prov[str(seed)]["blocks"]:
            scramble_prov[str(seed)]["blocks"].append(block.key)
        drive_idx = np.concatenate([dns[t] for t in DRIVERS[block.driver]])
        t0 = clock()
        warm, out = rh.simulate(fb, condition, seed, drive_idx, record)
        seconds = clock() - t0
        steps, neurons = rh.extract_spikes(warm["_spikes"] + out["_spikes"], rec_mask)
        meta = rh.run_meta(condition, seed, warm, out, vnc, record, seconds)
        meta["block"] = block.key
        meta["model"] = block.model
        meta["driver"] = block.driver
        meta["driver_types"] = list(DRIVERS[block.driver])
        meta["driven_indices"] = [int(i) for i in drive_idx] if condition != "BASELINE" else []
        meta["props"] = model["props"]
        meta["rewire_seconds"] = round(rewire_s, 1)
        meta["when"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        st = out["_state"]
        if MODELS[block.model]["depress"] is not None and "depress_A" in st:
            A = np.asarray(st["depress_A"], dtype=np.float64)
            meta["resource_mean_at_end"] = OrderedDict(
                driven=float(A[drive_idx].mean()), leg_mn=float(A[groups["all"]].mean()),
                vnc=float(A[vnc].mean()), all=float(A.mean()), min=float(A.min()))
        key = f"{block.key}__{condition}__s{seed}"
        arrays[f"{key}__steps"], arrays[f"{key}__neurons"] = steps, neurons
        metas.append(meta)
        order.append([block.key, condition, int(seed)])
        w_steps, w_neurons = rh.window_spikes(steps, neurons)
        r, _ = rh.analyze_run(w_steps, w_neurons, seed, groups, meta, dn_json)
        metrics.setdefault(block.key, OrderedDict()).setdefault(condition, OrderedDict())[seed] = r
        dom = rh.dominant_peak(r["m1"])
        drv = ", ".join(f"{t} {np.mean(meta['dn_rates_hz'][t]):.0f} Hz" for t in DRIVERS[block.driver])
        m1_hz = "-" if r["m1"]["peak_hz"] is None else f"{r['m1']['peak_hz']:.1f} Hz"
        dom_hz = "-" if dom["dominant_hz"] is None else f"{dom['dominant_hz']:.1f} Hz"
        m2 = "".join("+" if r["m2"][s]["passed"] else "." for s in LEGS)
        res_a = ""
        if "resource_mean_at_end" in meta:
            rm = meta["resource_mean_at_end"]
            res_a = f"  A driven {rm['driven']:.3f} legMN {rm['leg_mn']:.3f}"
        log(f"{block.key:9s} {condition:9s} seed {seed}: {seconds:5.1f} s (+{rewire_s:.1f} s rewire)  "
            f"leg MN spikes {r['leg_mn_spikes']:7d}  VNC active {meta['vnc_active_fraction']:.4f}  "
            f"M1 {'pass' if r['m1']['passed'] else 'fail'} {m1_hz} dominant {dom_hz}  M2 {m2}  {drv}{res_a}")
        if seconds > RUN_TIME_STOP_S:
            stop.update(stopped=True, after_run=[block.key, condition, int(seed)],
                        reason=f"run took {seconds:.1f} s > {RUN_TIME_STOP_S:.0f} s budget guard (protocol section 7)")
            raise ProtocolStop(stop["reason"])
        return steps, neurons

    try:
        try:
            # G0: the port check
            g0 = blocks()["G0"]
            steps, neurons = one(g0, "DRIVE", 0)
            keep = v1_rec_mask[neurons]
            gate = compare_gate(steps[keep], neurons[keep], ref_steps, ref_neurons, fb.n)
            gate["reference"] = str(gate_reference)
            gate["restricted_to"] = f"v1's {int(v1_rec_mask.sum())} recorded neurons"
            gate["brain"] = f"{type(fb).__module__}.{type(fb).__name__} on {getattr(fb, 'device', 'numpy')}"
            log(f"G0 gate: {'PASSED' if gate['passed'] else 'FAILED'}  {json.dumps(gate)}")
            if not gate["passed"]:
                stop.update(stopped=True, after_run=["G0", "DRIVE", 0],
                            reason="G0 failed: the GPU STOCK run does not reproduce v1's spikes bit for bit "
                                   "(protocol section 4); v2 does not start")
                raise ProtocolStop(stop["reason"])
            if gate_only:
                stop.update(stopped=True, after_run=["G0", "DRIVE", 0],
                            reason="gate only (--gate-only, or --brain numpy which has no properties): "
                                   "the property and driver blocks were not run")
                raise ProtocolStop(stop["reason"])
            # A, C
            for P in PROPERTIES:
                b = blocks()[P]
                for condition in b.conditions:
                    for seed in b.seeds:
                        one(b, condition, seed)
                v = rh.verdicts(metrics[P])
                log(f"block {P}: PASS={v['PASS']} M1 {v['m1']['drive_seeds_passing']}/6 "
                    f"M2 {v['m2']['segments_passing']}/3 M4 scrambled fails {v['m4']['scrambled_seeds_failing']}/6 "
                    f"baseline fails {v['m4']['baseline_seeds_failing']}/6  score {score(v)}")
            # P*, decided here, before any D run
            p_star = best_property({P: rh.verdicts(metrics[P]) for P in PROPERTIES})
            p_star["decided_after"] = list(PROPERTIES)
            p_star["decided_before"] = "D on STOCK and D on P*"
            log(f"P* = {p_star['property']} by the section-6 rule: scores {json.dumps(p_star['scores'])}")
            # D on STOCK, then D on P*
            for key, b in blocks(p_star["property"]).items():
                if key in ("G0",) + PROPERTIES:
                    continue
                for condition in b.conditions:
                    for seed in b.seeds:
                        one(b, condition, seed)
        finally:
            rewire(None)
    except ProtocolStop:
        log(f"STOPPED: {stop['reason']}")
        save(final=False)
        raise
    save(final=True)
    return Path(out_path)


# ---- analysis (no brain) ---------------------------------------------------------

def v1_side_by_side(path: Path = V1_RESULT) -> OrderedDict:
    """
    What v1 found, read from build/cord_rhythm.json and never rewritten: its
    verdicts, its score under the P* rule, its STRICT under the v2 rule, and
    its BASELINE per seed (the baseline of the D-on-STOCK verdicts).
    """
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    per_seed = OrderedDict((c, OrderedDict((int(s), r) for s, r in d["per_seed"][c].items())) for c in d["per_seed"])
    v = d["verdicts"]
    drive = OrderedDict()
    for s, r in per_seed["DRIVE"].items():
        kb, kd = r["m1"].get("peak_lag_bins"), r["post_hoc"].get("dominant_lag_bins")
        drive[s] = OrderedDict(m1d=OrderedDict(band_peak_is_dominant=None if (kb is None or kd is None) else bool(kb == kd)))
    st = strict(v, drive)
    out = OrderedDict(source=str(path), md5=md5_file(path), PASS=bool(d["PASS"]), STRICT=st["STRICT"],
                      m1d_drive_seeds_passing=st["m1d_drive_seeds_passing"], score=list(score(v)),
                      m1_drive_seeds_passing=v["m1"]["drive_seeds_passing"],
                      m2_segments_passing=v["m2"]["segments_passing"],
                      m2_seeds_per_segment=OrderedDict((k, x["seeds_passing"]) for k, x in v["m2"]["segments"].items()),
                      m4_scrambled_seeds_failing=v["m4"]["scrambled_seeds_failing"],
                      m4_baseline_seeds_failing=v["m4"]["baseline_seeds_failing"])
    out["summary"] = OrderedDict()
    for c, s in d["summary"].items():
        out["summary"][c] = OrderedDict(
            m1_peak_hz=s["m1_peak_hz"], m1_passed=s["m1_passed"], dominant_peak_hz=s["post_hoc_dominant_peak_hz"],
            mean_rate_hz_per_leg_mn_all=s["mean_rate_hz_per_leg_mn"]["all"],
            leg_mn_active_per_seed=s["leg_mn_active_per_seed"], vnc_active_fraction_mean=s["vnc_active_fraction_mean"],
            dn_rates_hz_mean=s["dn_rates_hz_mean"], seconds_per_run_mean=s["seconds_per_run_mean"])
    out["baseline_m1_passed_per_seed"] = OrderedDict((str(s), bool(r["m1"]["passed"])) for s, r in per_seed["BASELINE"].items())
    out["_baseline_per_seed"] = OrderedDict((s, OrderedDict(m1=OrderedDict(passed=bool(r["m1"]["passed"]))))
                                            for s, r in per_seed["BASELINE"].items())
    return out


def extras_of(r: dict, counts: dict, meta: dict, driver_types) -> None:
    """The v2 reports of one run (section 5), added to analyze_run's metrics in place."""
    r["m1d"] = m1_dominance(r["m1"])
    r["dominant_hz"] = r["m1d"]["dominant_hz"]
    r["lr_zero_lag_corr"] = OrderedDict()
    for seg in LEGS:
        c = rh.crosscorr(counts[f"{seg}L"], counts[f"{seg}R"], 0)
        r["lr_zero_lag_corr"][seg] = None if c is None else float(c[0])
    r["dn_saturation"] = OrderedDict()
    for t in driver_types:
        cells = r["dn_rates_hz"][t]["cells"]
        r["dn_saturation"][t] = OrderedDict(mean=float(r["dn_rates_hz"][t]["mean"] / DRIVE_HZ),
                                            cells=[float(c["hz"] / DRIVE_HZ) for c in cells])
    if "resource_mean_at_end" in meta:
        r["resource_mean_at_end"] = meta["resource_mean_at_end"]
    r["block"], r["model"], r["driver"] = meta["block"], meta["model"], meta["driver"]


def block_summary(block: Block, runs: dict) -> OrderedDict:
    """v1's summarize over the block's own conditions plus the v2 reports, per condition."""
    own = OrderedDict((c, runs[c]) for c in block.conditions if c in runs)
    s = rh.summarize(own)
    for c, d in own.items():
        seeds = sorted(d)
        s[c]["m1d_band_peak_is_dominant"] = [d[k]["m1d"]["band_peak_is_dominant"] for k in seeds]
        s[c]["dominant_hz"] = [d[k]["dominant_hz"] for k in seeds]
        s[c]["lr_zero_lag_corr"] = OrderedDict((seg, [d[k]["lr_zero_lag_corr"][seg] for k in seeds]) for seg in LEGS)
        s[c]["dn_saturation_mean"] = OrderedDict(
            (t, float(np.mean([d[k]["dn_saturation"][t]["mean"] for k in seeds]))) for t in DRIVERS[block.driver])
        s[c]["dn_rates_hz_mean_all_recorded"] = OrderedDict(
            (t, float(np.mean([d[k]["dn_rates_hz"][t]["mean"] for k in seeds]))) for t in RECORD_TYPES)
        s[c]["brain_neurons_fired_mean"] = float(np.mean([d[k]["brain_neurons_fired"] for k in seeds]))
        s[c]["vnc_neurons_fired"] = [d[k]["vnc_neurons_fired"] for k in seeds]
        if all("resource_mean_at_end" in d[k] for k in seeds):
            s[c]["resource_mean_at_end"] = OrderedDict(
                (f, float(np.mean([d[k]["resource_mean_at_end"][f] for k in seeds]))) for f in ("driven", "leg_mn", "vnc", "all"))
    return s


def analyze(spikes_path: Path = SPIKES, motor_map_path: Path = MOTOR_MAP, v1_result_path: Path = V1_RESULT) -> OrderedDict:
    """
    Every metric and verdict from the saved spikes; deterministic given the
    files, and it needs no brain. P* is re-derived from the A and C metrics
    and checked against the decision stored at run time (the one the D-on-P*
    runs were made with); a disagreement is written, not hidden.
    """
    doc = json.loads(Path(motor_map_path).read_text(encoding="utf-8"))
    groups = rh.leg_groups(doc)
    z = np.load(spikes_path, allow_pickle=False)
    metas = {(m["block"], m["condition"], m["seed"]): m for m in json.loads(str(z["meta_json"]))}
    dns = json.loads(str(z["dn_json"]))
    gate = json.loads(str(z["gate_json"]))
    p_star_run = json.loads(str(z["p_star_json"]))
    stop = json.loads(str(z["stop_json"]))
    protocol = json.loads(str(z["protocol_json"]))
    p_star_key = None if p_star_run is None else p_star_run["property"]
    grid = blocks(p_star_key)
    v1 = v1_side_by_side(v1_result_path) if Path(v1_result_path).exists() else None

    per_run, series, complete = OrderedDict(), {}, OrderedDict()
    for key, b in grid.items():
        per_run[key] = OrderedDict()
        missing = []
        for condition in b.conditions:
            per_run[key][condition] = OrderedDict()
            for seed in b.seeds:
                k = f"{key}__{condition}__s{seed}"
                if f"{k}__steps" not in z.files:
                    missing.append(k)
                    continue
                steps, neurons = rh.window_spikes(z[f"{k}__steps"], z[f"{k}__neurons"])
                meta = metas[(key, condition, seed)]
                r, counts = rh.analyze_run(steps, neurons, seed, groups, meta, dns)
                extras_of(r, counts, meta, DRIVERS[b.driver])
                per_run[key][condition][seed] = r
                series[(key, condition, seed)] = counts
        complete[key] = not missing

    out_blocks = OrderedDict()
    for key, b in grid.items():
        if key == "G0":
            continue
        ob = OrderedDict(model=b.model, switches=json.loads(json.dumps(MODELS[b.model])),
                         driver=b.driver, driver_types=list(DRIVERS[b.driver]),
                         driven_cells=OrderedDict((t, dns[t]) for t in DRIVERS[b.driver]),
                         conditions=list(b.conditions), seeds=list(b.seeds), complete=complete[key])
        if b.baseline_from == "v1":
            ob["baseline_source"] = "v1 build/cord_rhythm.json per_seed BASELINE (STOCK, silent 6/6; not rerun)"
            base = v1["_baseline_per_seed"] if v1 is not None else None
        else:
            ob["baseline_source"] = f"BASELINE_{b.baseline_from} of this protocol"
            base = per_run.get(b.baseline_from, {}).get("BASELINE") or None
        runs = per_run[key]
        props = next((m["props"] for (bk, _, _), m in metas.items() if bk == key), None)
        ob["props"] = props
        if complete[key] and base is not None and len(base) == len(SEEDS):
            per_seed = OrderedDict(DRIVE=runs["DRIVE"], SCRAMBLED=runs["SCRAMBLED"], BASELINE=base)
            v = rh.verdicts(per_seed)
            st = strict(v, runs["DRIVE"])
            ob.update(verdicts=v, PASS=v["PASS"], strict=st, STRICT=st["STRICT"], score=list(score(v)),
                      summary=block_summary(b, runs))
        else:
            ob.update(verdicts=None, PASS=None, strict=None, STRICT=None, score=None,
                      summary=block_summary(b, runs) if any(runs.values()) else None,
                      incomplete="not every run of this block exists in the spike file"
                                 if not complete[key] else "its BASELINE is not available")
        out_blocks[key] = ob

    p_star = None
    if all(complete.get(P) and out_blocks[P]["verdicts"] is not None for P in PROPERTIES):
        p_star = best_property({P: out_blocks[P]["verdicts"] for P in PROPERTIES})
        p_star["decided_at_run_time"] = p_star_run
        p_star["agrees_with_run_time_decision"] = (None if p_star_run is None
                                                    else bool(p_star_run["property"] == p_star["property"]))
    elif p_star_run is not None:
        p_star = OrderedDict(decided_at_run_time=p_star_run, note="A or C incomplete in this file; not re-derived")

    out = OrderedDict()
    out["stage"] = "2 (cord protocol v2)"
    out["question"] = ("which measured properties of fly neurons, absent from the stock simulator, does the wiring "
                       "need before it can produce a walking rhythm, if any?")
    out["PASS"] = OrderedDict((k, ob["PASS"]) for k, ob in out_blocks.items())
    out["STRICT"] = OrderedDict((k, ob["STRICT"]) for k, ob in out_blocks.items())
    out["evidence_rule"] = ("only STRICT counts as a walking rhythm (protocol section 8); a PASS that is not STRICT "
                            "passes v1's rule through a harmonic of a faster oscillation")
    out["gate_g0"] = gate
    out["p_star"] = p_star
    out["stopped"] = stop
    out["protocol"] = protocol
    out["protocol"]["md5_now"] = md5_file(PROTOCOL) if PROTOCOL.exists() else None
    out["blocks"] = out_blocks
    out["constants"] = rh.CONSTANTS
    out["v2_constants"] = V2_CONSTANTS
    model = OrderedDict(rh.MODEL)
    model["properties"] = OrderedDict((P, out_blocks[P]["props"]) for P in PROPERTIES if P in out_blocks)
    model["note"] = "the stock model of v1 with one property switched on per block (cord/brain_props.py)"
    out["model"] = model
    out["provenance"] = OrderedDict(
        spikes=str(spikes_path), motor_map=str(motor_map_path), motor_map_provenance=doc["provenance"],
        graph=json.loads(str(z["graph_provenance_json"])), scramble=json.loads(str(z["scramble_json"])),
        descending_neurons=dns, recorded_neurons=int(len(z["recorded_indices"])),
        populations=OrderedDict((k, int(len(vv))) for k, vv in groups.items()),
        run_order=json.loads(str(z["run_order_json"])), n_runs=len(metas))
    out["v1"] = None if v1 is None else OrderedDict((k, v) for k, v in v1.items() if not k.startswith("_"))
    out["per_run"] = OrderedDict((k, OrderedDict((c, OrderedDict((str(s), r) for s, r in d.items()))
                                                 for c, d in runs.items())) for k, runs in per_run.items())
    out["_series"] = series
    return out


def write_result(res: OrderedDict, path: Path = RESULT) -> Path:
    return rh.write_result(res, path)


# ---- the figure: one row per block --------------------------------------------------

def _v1_row(v1_spikes: Path, v1_result: Path, groups):
    """v1's DRIVE / SCRAMBLED seed 0 for the top row, read from its files."""
    if not (Path(v1_spikes).exists() and Path(v1_result).exists()):
        return None
    z = np.load(v1_spikes, allow_pickle=False)
    d = json.loads(Path(v1_result).read_text(encoding="utf-8"))
    row = OrderedDict()
    for cond in ("DRIVE", "SCRAMBLED"):
        steps, neurons = rh.window_spikes(z[f"{cond}__s0__steps"], z[f"{cond}__s0__neurons"])
        row[cond] = OrderedDict(counts=rh.population_counts(steps, neurons, groups), r=d["per_seed"][cond]["0"])
    row["text"] = [f"v1 STOCK (read from {Path(v1_result).name})", f"PASS = {d['PASS']}",
                   f"M1 {d['verdicts']['m1']['drive_seeds_passing']}/6  M2 {d['verdicts']['m2']['segments_passing']}/3  "
                   f"M4 scrambled fails {d['verdicts']['m4']['scrambled_seeds_failing']}/6",
                   f"dominant Hz {[None if x is None else round(x, 1) for x in d['summary']['DRIVE']['post_hoc_dominant_peak_hz']]}"]
    return row


def figure(res: OrderedDict, path: Path = FIGURE, seed: int = 0, v1_spikes: Path = V1_SPIKES,
           v1_result: Path = V1_RESULT, motor_map_path: Path = MOTOR_MAP) -> Path:
    """
    One row per verdict block (v1 STOCK on top, read from its files): leg
    rates and the autocorrelation of DRIVE seed 0, the autocorrelation of
    SCRAMBLED seed 0, the left-right cross-correlations, and the verdict.
    Same panels as v1's figure, drawn by v1's painters.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = rh.leg_groups(json.loads(Path(motor_map_path).read_text(encoding="utf-8")))
    pops = res["provenance"]["populations"]
    keys = [k for k in res["blocks"]]
    v1row = _v1_row(v1_spikes, v1_result, groups)
    rows = ([("v1 STOCK", None)] if v1row is not None else []) + [(k, res["blocks"][k]) for k in keys]
    fig, axes = plt.subplots(len(rows), 5, figsize=(27, 3.6 * len(rows)), squeeze=False)
    for i, (key, ob) in enumerate(rows):
        if ob is None:
            drive_counts, drive_r = v1row["DRIVE"]["counts"], v1row["DRIVE"]["r"]
            scr_r = v1row["SCRAMBLED"]["r"]
            text = v1row["text"]
            label = "v1 STOCK, DNa01+DNa02"
        else:
            label = f"{key}: {ob['model']} + {'+'.join(ob['driver_types'])}"
            pr = res["per_run"][key]
            drive_r = pr.get("DRIVE", {}).get(str(seed))
            scr_r = pr.get("SCRAMBLED", {}).get(str(seed))
            drive_counts = res["_series"].get((key, "DRIVE", seed))
            text = [label, f"PASS = {ob['PASS']}   STRICT = {ob['STRICT']}"]
            if ob["verdicts"] is not None:
                v, st = ob["verdicts"], ob["strict"]
                segs = ", ".join(f"{s} {x['seeds_passing']}/6" for s, x in v["m2"]["segments"].items())
                text += [f"M1 {v['m1']['drive_seeds_passing']}/6  M1d {st['m1d_drive_seeds_passing']}/6  "
                         f"M2 {v['m2']['segments_passing']}/3 ({segs})",
                         f"M4 scrambled fails {v['m4']['scrambled_seeds_failing']}/6, baseline fails "
                         f"{v['m4']['baseline_seeds_failing']}/6   score {tuple(ob['score'])}"]
                for cond in ob["conditions"]:
                    s = ob["summary"][cond]
                    dom = [None if x is None else round(x, 1) for x in s["dominant_hz"]]
                    text.append(f"{cond}: {s['mean_rate_hz_per_leg_mn']['all']:.1f} Hz/leg MN, "
                                f"{s['leg_mn_active_mean']:.0f}/381 active, VNC {s['vnc_active_fraction_mean']:.3f}, "
                                f"DN sat {', '.join(f'{t} {x:.2f}' for t, x in s['dn_saturation_mean'].items())}")
                    text.append(f"   dominant Hz {dom}")
                    if "resource_mean_at_end" in s:
                        rm = s["resource_mean_at_end"]
                        text.append(f"   resource A: driven {rm['driven']:.3f} leg MN {rm['leg_mn']:.3f} VNC {rm['vnc']:.3f}")
            else:
                text.append(str(ob.get("incomplete")))
        ax = axes[i, 0]
        if drive_counts is not None:
            rh.plot_leg_rates(ax, drive_counts, pops, f"{label}\nDRIVE seed {seed}: leg MN rate per neuron", legend=(i == 0))
        else:
            ax.axis("off")
        ax = axes[i, 1]
        if drive_r is not None:
            rh.plot_autocorr(ax, drive_r["m1"], f"DRIVE: all-leg-MN autocorrelation (M1 {'PASS' if drive_r['m1']['passed'] else 'fail'})")
        else:
            ax.axis("off")
        ax = axes[i, 2]
        if scr_r is not None:
            rh.plot_autocorr(ax, scr_r["m1"], f"SCRAMBLED: autocorrelation (M1 {'PASS' if scr_r['m1']['passed'] else 'fail'})")
        else:
            ax.axis("off")
        ax = axes[i, 3]
        if drive_r is not None:
            rh.plot_left_right(ax, drive_r, "DRIVE: left vs right, one period (M2)")
        else:
            ax.axis("off")
        ax = axes[i, 4]
        ax.axis("off")
        ax.text(0.0, 1.0, "\n".join(text), va="top", ha="left", fontsize=8, family="monospace", transform=ax.transAxes)
    g = res["gate_g0"]
    ps = res["p_star"]
    fig.suptitle("therealfly cord protocol v2: one measured property at a time, and the literature driver "
                 f"(G0 gate {'passed' if g and g.get('passed') else 'FAILED'}; "
                 f"P* = {ps['property'] if ps and 'property' in ps else '-'})")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def print_report(res: OrderedDict) -> None:
    g = res["gate_g0"]
    print(f"\nG0 gate: {'passed' if g and g.get('passed') else 'FAILED'}  {json.dumps(g)}")
    if res["stopped"]["stopped"]:
        print(f"STOPPED: {res['stopped']['reason']}")
    for key, ob in res["blocks"].items():
        print(f"\n{key} ({ob['model']} + {'+'.join(ob['driver_types'])}): PASS = {ob['PASS']}  STRICT = {ob['STRICT']}")
        if ob["verdicts"] is None:
            print(f"   {ob.get('incomplete')}")
            continue
        v, st = ob["verdicts"], ob["strict"]
        print(f"   M1 {v['m1']['drive_seeds_passing']}/6  M1d {st['m1d_drive_seeds_passing']}/6  "
              f"M2 {v['m2']['segments_passing']}/3 ({ {k: x['seeds_passing'] for k, x in v['m2']['segments'].items()} })  "
              f"M3 {M3_JOINT} legs {v['m3']['joints'][M3_JOINT]['legs_passing']}/6  "
              f"M4 scrambled fails {v['m4']['scrambled_seeds_failing']}/6 baseline fails {v['m4']['baseline_seeds_failing']}/6  "
              f"score {tuple(ob['score'])}")
        for cond in ob["conditions"]:
            s = ob["summary"][cond]
            print(f"   {cond}: M1 Hz {[None if x is None else round(x, 1) for x in s['m1_peak_hz']]} passed {s['m1_passed']}; "
                  f"dominant Hz {[None if x is None else round(x, 1) for x in s['dominant_hz']]}; "
                  f"M1d {s['m1d_band_peak_is_dominant']}")
            print(f"      {s['mean_rate_hz_per_leg_mn']['all']:.2f} Hz/leg MN, active {s['leg_mn_active_per_seed']}/381, "
                  f"VNC active {s['vnc_active_fraction_mean']:.4f}, DN saturation "
                  f"{ {t: round(x, 2) for t, x in s['dn_saturation_mean'].items()} }, "
                  f"DN Hz { {t: round(x, 1) for t, x in s['dn_rates_hz_mean_all_recorded'].items()} }")
            for seg in LEGS:
                print(f"      M2 {seg} phase {[None if x is None else round(x) for x in s['m2_phase_deg'][seg]]} "
                      f"zero-lag {[None if x is None else round(x, 2) for x in s['lr_zero_lag_corr'][seg]]}")
            if "resource_mean_at_end" in s:
                print(f"      resource A at end: { {k: round(x, 3) for k, x in s['resource_mean_at_end'].items()} }")
    if res["p_star"]:
        print(f"\nP* = {res['p_star'].get('property')}  {json.dumps(res['p_star'].get('scores'))}")
    if res["v1"]:
        print(f"v1 STOCK: PASS {res['v1']['PASS']} STRICT {res['v1']['STRICT']} score {tuple(res['v1']['score'])}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    brain = "cuda"
    if "--brain" in argv:
        brain = argv[argv.index("--brain") + 1]
    gate_only = "--gate-only" in argv or brain == "numpy"
    code = 0
    if "--analyze" not in argv:
        try:
            run_all(brain_kind=brain, gate_only=gate_only)
        except ProtocolStop as e:
            print(f"protocol stopped: {e}", flush=True)
            code = 2
    res = analyze()
    write_result(res)
    figure(res)
    print_report(res)
    print(f"wrote {RESULT} and {FIGURE}")
    return code


if __name__ == "__main__":
    sys.exit(main())
