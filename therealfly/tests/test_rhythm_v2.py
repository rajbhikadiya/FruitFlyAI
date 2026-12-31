"""
Cord protocol v2 checks, on fakes: the run list is the protocol's (85 runs,
the blocks, the conditions, seeds 0-5), the drive is v1's to the constant,
each model switches one property on and never two, the numbers in the code
are the numbers in cord/PROTOCOL_V2.md, the P* and STRICT rules do what
section 6 says on synthetic verdicts, the G0 comparison finds the first
divergent step, and the whole runner walks the grid on a fake brain that
plants known spike trains, writes the spike file, decides P* in code, and
`analyze` re-derives the same json from that file with v1's result read
and never rewritten. The checks on the real result file run only once
build/cord_v2_rhythm.json exists. No brain is ever loaded and no torch is
imported.
"""
import json
import re
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np

from cord import rhythm as rh
from cord import rhythm_v2 as v2

ROOT = Path(__file__).resolve().parent.parent


def periodic(hz, n_steps, rng, prob, neurons, offset_steps=0, jitter_steps=15):
    """Each neuron fires with `prob` in every burst of a periodic train; (steps, neurons) arrays."""
    period = int(round(1000.0 / hz / rh.DT_MS))
    steps, cells = [], []
    for centre in range(period // 2 + offset_steps, n_steps, period):
        hit = neurons[rng.random(len(neurons)) < prob]
        s = centre + rng.normal(0, jitter_steps, len(hit)).round().astype(int)
        ok = (s >= 0) & (s < n_steps)
        steps.append(s[ok])
        cells.append(hit[ok])
    if not steps:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(steps), np.concatenate(cells)


class FakeBrain:
    """
    The interface the runner uses, with the real graph's size and the
    protocol's DN cells at their real indices and bodyIds, a toy wiring for
    the scramble, and planted spikes: on the original wiring a driven run
    gives a 10 Hz train on every leg motor neuron, right legs half a period
    after left legs (or in phase, per model, so P* has something to choose);
    on a scrambled wiring a Poisson train of the same size; with no drive,
    silence. Deterministic in (seed, wiring, driven cells, model).
    """

    def __init__(self, groups, antiphase=None, resource=0.25):
        n = 165122
        self.n = n
        self.groups = groups
        self.antiphase = antiphase or {"STOCK": True, "A": True, "C": True}
        self.resource = resource
        self.types = np.full(n, "", dtype="<U8")
        self.bodies = np.arange(n, dtype=np.int64) + 5_000_000
        for t, (idx, bodies) in v2.DN_TABLE.items():
            for i, b in zip(idx, bodies):
                self.types[i] = t
                self.bodies[i] = b
        self.superclass = np.full(n, "cb_intrinsic", dtype="<U16")
        self.superclass[groups["all"]] = "vnc_motor"
        self.superclass[150000:160000] = "vnc_intrinsic"
        rng = np.random.default_rng(99)
        self._original = np.concatenate([rng.integers(150000, 160000, 1500), rng.integers(0, 1000, 500)]).astype(np.int32)
        self._indices = self._original
        self.delay_ms = 0.0
        self.depress = None
        self.device = "fake"
        self.calls = []

    @property
    def indices(self):
        return self._indices

    @indices.setter
    def indices(self, value):
        self._indices = value

    def model_key(self):
        if self.delay_ms:
            return "A"
        if self.depress:
            return "C"
        return "STOCK"

    def props(self):
        return OrderedDict(delay=OrderedDict(on=bool(self.delay_ms), delay_ms=self.delay_ms),
                           adapt=OrderedDict(on=False),
                           depress=OrderedDict(on=self.depress is not None,
                                               f=None if self.depress is None else self.depress[0]))

    def run(self, drive, steps, gains=None, record=None, seed=0, spike_log=False, state=None):
        wiring = "original" if self._indices is self._original else "scrambled"
        driven = np.concatenate([np.asarray(k, dtype=np.int64) for k in drive]) if drive else np.zeros(0, np.int64)
        rates = {k: (float(next(iter(drive.values()))) if drive else 0.0) for k in drive} if drive else {}
        self.calls.append(OrderedDict(steps=steps, seed=seed, from_state=state is not None, wiring=wiring,
                                      driven=driven.tolist(), rates=list(rates.values()),
                                      model=self.model_key(), record=list(record or {})))
        model = self.model_key()
        log = [np.zeros(0, np.int32) for _ in range(steps)]
        fired = set()
        if len(driven):
            rng = np.random.default_rng([int(seed), len(driven), {"STOCK": 0, "A": 1, "C": 2}[model],
                                         0 if wiring == "original" else 1])
            legs = self.groups
            if wiring == "original":
                left = np.concatenate([legs[f"{leg}L"] for leg in rh.LEGS])
                right = np.concatenate([legs[f"{leg}R"] for leg in rh.LEGS])
                # unequal sides: with equal bursts a perfect anti-phase pair makes the ALL-leg
                # population beat at 2f and the 10 Hz band peak is its harmonic under M1d
                off = 250 if self.antiphase[model] else 0
                s1, c1 = periodic(10.0, steps, rng, 0.35, left)
                s2, c2 = periodic(10.0, steps, rng, 0.15, right, offset_steps=off)
                s, c = np.concatenate([s1, s2]), np.concatenate([c1, c2])
            else:
                k = 1700
                s = rng.integers(0, steps, k)
                c = rng.choice(legs["all"], k)
            for st, ce in zip(s, c):
                log[st] = np.append(log[st], np.int32(ce))
            for i in range(steps):
                if len(log[i]) > 1:
                    log[i] = np.unique(log[i]).astype(np.int32)
            fired = set(c.tolist()) | set(driven.tolist()) | set(range(150000, 150000 + (9000 if wiring == "scrambled" else 4000)))
        out = {}
        for name, sel in (record or {}).items():
            sel = np.asarray(sel)
            out[name] = np.where(np.isin(sel, driven), 350.0, 20.0 if len(driven) else 0.0)
        secs = steps * rh.DT_MS / 1000.0
        n_sp = sum(len(x) for x in log)
        out["_spikes_per_sec"] = n_sp / secs
        out["_total_hz"] = n_sp / secs / self.n
        out["_fired"] = np.array(sorted(fired), dtype=np.int64)
        out["_mean_mv"] = -52.0
        st = {"v": np.full(self.n, -52.0, np.float32), "refr": np.zeros(self.n, np.int32), "rng": {"fake": seed}}
        if self.depress:
            st["depress_A"] = np.full(self.n, self.resource, np.float32)
        out["_state"] = st
        if spike_log:
            out["_spikes"] = log
        return out


def _groups():
    if not rh.MOTOR_MAP.exists():
        raise unittest.SkipTest("build/motor_map.json not built")
    return rh.leg_groups(json.loads(rh.MOTOR_MAP.read_text(encoding="utf-8")))


def _reference_from(fake, groups, path):
    """v1's own runner on the fake (v1's recorded set, v1's record), so the gate has a reference to hit."""
    vnc = rh.vnc_mask(fake.superclass)
    dns = rh.dn_indices(fake)
    drive_idx = np.concatenate([dns[t] for t in rh.DRIVE_TYPES])
    motor = np.array([e["index"] for e in json.loads(rh.MOTOR_MAP.read_text(encoding="utf-8"))["motor_neurons"]])
    rec_idx = np.unique(np.concatenate([motor] + list(dns.values())))
    rec_mask = np.zeros(fake.n, dtype=bool)
    rec_mask[rec_idx] = True
    record = OrderedDict((t, dns[t]) for t in rh.SANITY_TYPES)
    steps, neurons, _ = rh.run_one(fake, "DRIVE", 0, drive_idx, rec_mask, record, vnc)
    np.savez_compressed(path, DRIVE__s0__steps=steps, DRIVE__s0__neurons=neurons, recorded_indices=rec_idx)
    return steps, neurons


class TestGrid(unittest.TestCase):
    def test_run_list_is_the_protocols_85(self):
        rl = v2.run_list("A")
        self.assertEqual(len(rl), 85)
        self.assertEqual(len(v2.run_list()), 61)            # before P* is known
        self.assertEqual(v2.V2_CONSTANTS["runs"]["total"], 85)
        counts = OrderedDict()
        for b, _, _ in rl:
            counts[b] = counts.get(b, 0) + 1
        self.assertEqual(list(counts.items()),
                         [("G0", 1), ("A", 18), ("C", 18), ("STOCK_D1", 12), ("STOCK_D2", 12), ("A_D1", 12), ("A_D2", 12)])
        self.assertEqual(rl[0], ("G0", "DRIVE", 0))
        self.assertEqual(rl[1:19], [("A", c, s) for c in ("DRIVE", "SCRAMBLED", "BASELINE") for s in range(6)])

    def test_blocks_models_drivers_and_baselines(self):
        b = v2.blocks("C")
        self.assertEqual(list(b), ["G0", "A", "C", "STOCK_D1", "STOCK_D2", "C_D1", "C_D2"])
        self.assertEqual((b["A"].model, b["A"].driver, b["A"].baseline_from), ("A", "V1", "A"))
        self.assertEqual((b["C"].model, b["C"].driver, b["C"].baseline_from), ("C", "V1", "C"))
        self.assertEqual((b["STOCK_D1"].model, b["STOCK_D1"].driver, b["STOCK_D1"].baseline_from), ("STOCK", "D1", "v1"))
        self.assertEqual((b["C_D2"].model, b["C_D2"].driver, b["C_D2"].baseline_from), ("C", "D2", "C"))
        for k in ("STOCK_D1", "STOCK_D2", "C_D1", "C_D2"):
            self.assertEqual(b[k].conditions, ("DRIVE", "SCRAMBLED"))
        for k in ("A", "C"):
            self.assertEqual(b[k].conditions, ("DRIVE", "SCRAMBLED", "BASELINE"))
        self.assertEqual(b["G0"].seeds, (0,))
        self.assertEqual(v2.verdict_blocks("A"), ["A", "C", "STOCK_D1", "STOCK_D2", "A_D1", "A_D2"])
        with self.assertRaises(ValueError):
            v2.blocks("B")

    def test_seeds_are_v1s(self):
        for b in v2.blocks("A").values():
            if b.key != "G0":
                self.assertEqual(b.seeds, tuple(rh.SEEDS))
        self.assertEqual(v2.V2_CONSTANTS["seeds"], [0, 1, 2, 3, 4, 5])
        if rh.RESULT.exists():
            v1 = json.loads(rh.RESULT.read_text(encoding="utf-8"))
            self.assertEqual(v1["constants"]["seeds"], v2.V2_CONSTANTS["seeds"])

    def test_drive_is_v1s(self):
        self.assertEqual(v2.DRIVERS["V1"], tuple(rh.DRIVE_TYPES))
        self.assertEqual((v2.V2_CONSTANTS["drive_hz"], v2.V2_CONSTANTS["warmup_steps"], v2.V2_CONSTANTS["drive_steps"]),
                         (150.0, 1000, 7500))
        self.assertEqual((rh.DRIVE_HZ, rh.WARMUP_STEPS, rh.DRIVE_STEPS), (150.0, 1000, 7500))
        idx = np.array([406, 704, 332, 130496])
        self.assertEqual(rh.drive_dict("DRIVE", idx), {(406, 704, 332, 130496): 150.0})
        self.assertEqual(rh.drive_dict("SCRAMBLED", idx), {(406, 704, 332, 130496): 150.0})
        self.assertEqual(rh.drive_dict("BASELINE", idx), {})
        if rh.RESULT.exists():
            c = json.loads(rh.RESULT.read_text(encoding="utf-8"))["constants"]
            self.assertEqual((c["drive_hz"], c["warmup_steps"], c["drive_steps"], c["drive_types"]),
                             (150.0, 1000, 7500, ["DNa01", "DNa02"]))

    def test_each_model_switches_one_property_and_never_two(self):
        self.assertEqual(v2.MODELS["STOCK"], {"delay_ms": 0.0, "depress": None})
        self.assertEqual(v2.MODELS["A"], {"delay_ms": 1.4, "depress": None})
        self.assertEqual(v2.MODELS["C"], {"delay_ms": 0.0, "depress": (0.78, 893.0)})
        self.assertEqual(v2.DELAY_STEPS, 7)
        self.assertAlmostEqual(v2.DELAY_STEPS * rh.DT_MS, v2.DELAY_MS)
        self.assertNotIn("B", v2.PROPERTIES)
        self.assertEqual(v2.PROPERTIES, ("A", "C"))

    def test_dn_table_is_the_protocols(self):
        self.assertEqual(v2.DN_TABLE["DNg100"], ((36, 46), (10045, 10056)))
        self.assertEqual(v2.DN_TABLE["DNb08"], ((1910, 1941, 2047, 2386), (12044, 12075, 12189, 12550)))
        self.assertEqual(v2.V2_CONSTANTS["driver_cells"], {"DNa01": 2, "DNa02": 2, "DNg100": 2, "DNb08": 4})
        self.assertEqual(v2.RECORD_TYPES, ("DNa01", "DNa02", "MDN", "DNp09", "DNg100", "DNb08"))


class TestConstantsMatchTheDocument(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not v2.PROTOCOL.exists():
            raise unittest.SkipTest("cord/PROTOCOL_V2.md missing")
        cls.doc = v2.PROTOCOL.read_text(encoding="utf-8")

    def test_delay(self):
        m = re.search(r"d = (\d+) steps = ([\d.]+) ms", self.doc)
        self.assertIsNotNone(m)
        self.assertEqual((int(m.group(1)), float(m.group(2))), (v2.DELAY_STEPS, v2.DELAY_MS))

    def test_depression(self):
        m = re.search(r"f = ([\d.]+), tau_rec = (\d+) ms", self.doc)
        self.assertIsNotNone(m)
        self.assertEqual((float(m.group(1)), float(m.group(2))), (v2.DEPRESS_F, v2.DEPRESS_TAU_MS))

    def test_adaptation_dropped(self):
        self.assertIn("### B. Spike-frequency adaptation (DROPPED", self.doc)
        self.assertNotIn("adapt", json.dumps(v2.MODELS))

    def test_drivers_and_counts(self):
        self.assertIn("| DNg100 | 2 | 36, 46 | 10045, 10056 | L, R |", self.doc)
        self.assertIn("| DNb08 | 4 | 1910, 1941, 2047, 2386 | 12044, 12075, 12189, 12550 | R, R, L, L |", self.doc)
        self.assertIn("D1 = DNg100 (both cells)", self.doc)
        self.assertIn("D2 = DNb08\n(all four cells)", self.doc)

    def test_run_count_budget_and_rules(self):
        self.assertIn("85 new runs", self.doc)
        self.assertIn(f"if a run exceeds {int(v2.RUN_TIME_STOP_S)} s the runner stops", self.doc)
        self.assertIn("(PASS, SCRAMBLED seeds failing M1 (0-6), M2\nsegments passing (0-3), DRIVE seeds passing M1 (0-6))", self.doc)
        self.assertIn(f"PASS and M1d true on\n>= {v2.STRICT_MIN_M1D_SEEDS}/6 DRIVE seeds", self.doc)
        self.assertIn(f"commit `{v2.PROTOCOL_COMMIT}`", self.doc)


def _v(passed, m4=6, m2=3, m1=6):
    return {"PASS": passed, "m4": {"scrambled_seeds_failing": m4}, "m2": {"segments_passing": m2},
            "m1": {"drive_seeds_passing": m1}}


class TestRules(unittest.TestCase):
    def test_score_tuple(self):
        self.assertEqual(v2.score(_v(True, 5, 2, 6)), (True, 5, 2, 6))

    def test_p_star_tie_goes_to_a(self):
        self.assertEqual(v2.best_property({"A": _v(False, 1, 0, 6), "C": _v(False, 1, 0, 6)})["property"], "A")

    def test_p_star_m4_before_m2_before_m1(self):
        self.assertEqual(v2.best_property({"A": _v(False, 1, 3, 6), "C": _v(False, 2, 0, 0)})["property"], "C")
        self.assertEqual(v2.best_property({"A": _v(False, 2, 1, 0), "C": _v(False, 2, 0, 6)})["property"], "A")
        self.assertEqual(v2.best_property({"A": _v(False, 2, 1, 3), "C": _v(False, 2, 1, 4)})["property"], "C")

    def test_p_star_pass_beats_everything(self):
        p = v2.best_property({"A": _v(False, 6, 3, 6), "C": _v(True, 5, 2, 5)})
        self.assertEqual(p["property"], "C")
        self.assertEqual(p["score"], [True, 5, 2, 5])
        self.assertEqual(p["scores"], {"A": [False, 6, 3, 6], "C": [True, 5, 2, 5]})

    def test_strict_needs_pass_and_five_dominant_seeds(self):
        runs = {s: {"m1d": {"band_peak_is_dominant": s < 5}} for s in range(6)}
        self.assertTrue(v2.strict(_v(True), runs)["STRICT"])
        self.assertFalse(v2.strict(_v(False), runs)["STRICT"])
        runs4 = {s: {"m1d": {"band_peak_is_dominant": s < 4}} for s in range(6)}
        st = v2.strict(_v(True), runs4)
        self.assertFalse(st["STRICT"])
        self.assertEqual(st["m1d_drive_seeds_passing"], 4)
        none = {s: {"m1d": {"band_peak_is_dominant": None}} for s in range(6)}
        self.assertFalse(v2.strict(_v(True), none)["STRICT"])

    def test_m1d_dominant_for_a_clean_10_hz_train_and_not_for_a_harmonic(self):
        rng = np.random.default_rng(0)
        s, _ = periodic(10.0, rh.DRIVE_STEPS, rng, 1.0, np.arange(40))
        m1 = rh.m1_rhythm(rh.bin_counts(s, rh.DRIVE_STEPS), seed=0)
        d = v2.m1_dominance(m1)
        self.assertTrue(m1["passed"])
        self.assertTrue(d["band_peak_is_dominant"])
        self.assertEqual(d["dominant_lag_bins"], m1["peak_lag_bins"])
        # period 11 bins (45.5 Hz): every multiple is a peak of equal height; the band peak
        # at 44 bins is a harmonic of the dominant 11-bin peak, as every v1 peak was
        counts = np.zeros(750)
        counts[::11] = 10.0
        m1 = rh.m1_rhythm(counts, seed=0)
        d = v2.m1_dominance(m1)
        self.assertEqual(m1["peak_lag_bins"], 44)
        self.assertEqual(d["dominant_lag_bins"], 11)
        self.assertFalse(d["band_peak_is_dominant"])
        self.assertTrue(d["band_peak_is_harmonic"])
        silent = rh.m1_rhythm(np.zeros(750), seed=0)
        self.assertIsNone(v2.m1_dominance(silent)["band_peak_is_dominant"])


class TestGate(unittest.TestCase):
    def test_identical_passes(self):
        s = np.array([1000, 1000, 1003, 2500], dtype=np.int32)
        n = np.array([5, 9, 5, 700], dtype=np.int32)
        g = v2.compare_gate(s, n, s, n, 1000)
        self.assertTrue(g["passed"])
        self.assertIsNone(g["first_divergent_step"])
        self.assertEqual((g["n_run_spikes"], g["n_reference_spikes"]), (4, 4))

    def test_one_moved_spike_fails_at_its_step(self):
        s = np.array([1000, 1000, 1003, 2500], dtype=np.int32)
        n = np.array([5, 9, 5, 700], dtype=np.int32)
        s2 = np.array([1000, 1000, 1004, 2500], dtype=np.int32)
        g = v2.compare_gate(s2, n, s, n, 1000)
        self.assertFalse(g["passed"])
        self.assertEqual(g["first_divergent_step"], 1003)
        self.assertEqual(g["identical_spikes_before_divergence"], 2)
        self.assertEqual((g["spikes_only_in_run"], g["spikes_only_in_reference"], g["spikes_in_both"]), (1, 1, 3))
        self.assertAlmostEqual(g["first_divergent_ms_after_warmup_start"], 1003 * rh.DT_MS)

    def test_a_missing_spike_fails(self):
        s = np.array([1000, 1003], dtype=np.int32)
        n = np.array([5, 5], dtype=np.int32)
        g = v2.compare_gate(s[:1], n[:1], s, n, 1000)
        self.assertFalse(g["passed"])
        self.assertEqual(g["first_divergent_step"], 1003)


class TestRunnerOnAFake(unittest.TestCase):
    """The whole grid on a fake brain: 85 runs, P* in code, the file, and analyze() from it."""

    @classmethod
    def setUpClass(cls):
        cls.groups = _groups()
        cls.tmp = Path(tempfile.mkdtemp(prefix="cord_v2_"))
        cls.ref = cls.tmp / "ref.npz"
        cls.spikes = cls.tmp / "spikes.npz"
        cls.log = cls.tmp / "run.log"
        # C anti-phase, A in phase: the rule must pick C (M2), not the tie-break
        cls.fake = FakeBrain(cls.groups, antiphase={"STOCK": True, "A": False, "C": True})
        _reference_from(FakeBrain(cls.groups), cls.groups, cls.ref)
        cls.v1_before = (rh.RESULT.read_bytes() if rh.RESULT.exists() else None,
                         rh.SPIKES.read_bytes() if rh.SPIKES.exists() else None)
        v2.run_all(open_brain_fn=lambda: cls.fake, out_path=cls.spikes, gate_reference=cls.ref, log_path=cls.log)
        cls.res = v2.analyze(cls.spikes)

    def test_every_run_of_the_grid_was_made_once_in_order(self):
        order = json.loads(str(np.load(self.spikes, allow_pickle=False)["run_order_json"]))
        self.assertEqual([tuple(x) for x in order], v2.run_list("C"))
        self.assertEqual(len(self.fake.calls), 2 * 85)      # warm-up + window per run

    def test_every_run_is_warmup_then_v1s_drive(self):
        for warm, win in zip(self.fake.calls[0::2], self.fake.calls[1::2]):
            self.assertEqual((warm["steps"], warm["driven"], warm["from_state"]), (1000, [], False))
            self.assertEqual((win["steps"], win["from_state"]), (7500, True))
            self.assertEqual(win["model"], warm["model"])
            self.assertEqual(win["record"], list(v2.RECORD_TYPES))
            if win["driven"]:
                self.assertEqual(win["rates"], [150.0])

    def test_models_wirings_and_drivers_per_run(self):
        order = json.loads(str(np.load(self.spikes, allow_pickle=False)["run_order_json"]))
        blocks = v2.blocks("C")
        for (block, cond, seed), win in zip(order, self.fake.calls[1::2]):
            b = blocks[block]
            self.assertEqual(win["model"], b.model, (block, cond, seed))
            self.assertEqual(win["wiring"], "scrambled" if cond == "SCRAMBLED" else "original", (block, cond, seed))
            expect = [] if cond == "BASELINE" else [i for t in v2.DRIVERS[b.driver] for i in v2.DN_TABLE[t][0]]
            self.assertEqual(win["driven"], expect, (block, cond, seed))
        self.assertIs(self.fake.indices, self.fake._original)     # restored at the end

    def test_one_scrambled_wiring_per_seed_across_blocks(self):
        scr = json.loads(str(np.load(self.spikes, allow_pickle=False)["scramble_json"]))
        self.assertEqual(sorted(int(s) for s in scr), list(rh.SEEDS))
        for s, p in scr.items():
            self.assertEqual(p["rng"], [int(s), 1])
            self.assertEqual(p["blocks"], ["A", "C", "STOCK_D1", "STOCK_D2", "C_D1", "C_D2"])
            self.assertGreater(p["n_entries_changed"], 0)
        self.assertEqual(len({p["md5"] for p in scr.values()}), 6)

    def test_gate_passed_and_p_star_is_c_by_the_rule(self):
        self.assertTrue(self.res["gate_g0"]["passed"])
        self.assertFalse(self.res["stopped"]["stopped"])
        self.assertEqual(self.res["p_star"]["property"], "C")
        self.assertTrue(self.res["p_star"]["agrees_with_run_time_decision"])
        self.assertEqual(self.res["p_star"]["decided_at_run_time"]["property"], "C")
        self.assertEqual(self.res["p_star"]["scores"]["A"][2], 0)      # in phase: no M2 segment
        self.assertEqual(self.res["p_star"]["scores"]["C"][2], 3)

    def test_verdicts_are_the_planted_ones(self):
        b = self.res["blocks"]
        self.assertEqual(list(b), ["A", "C", "STOCK_D1", "STOCK_D2", "C_D1", "C_D2"])
        for k in b:
            self.assertTrue(b[k]["complete"], k)
            self.assertEqual(b[k]["verdicts"]["m1"]["drive_seeds_passing"], 6, k)
            self.assertGreaterEqual(b[k]["verdicts"]["m4"]["scrambled_seeds_failing"], 5, k)
            self.assertEqual(b[k]["verdicts"]["m4"]["baseline_seeds_failing"], 6, k)
        self.assertFalse(b["A"]["PASS"])
        self.assertEqual(b["A"]["verdicts"]["m2"]["segments_passing"], 0)
        for k in ("C", "STOCK_D1", "STOCK_D2", "C_D1", "C_D2"):
            self.assertTrue(b[k]["PASS"], k)
            self.assertTrue(b[k]["STRICT"], k)
            self.assertEqual(b[k]["strict"]["m1d_drive_seeds_passing"], 6, k)
        self.assertEqual(self.res["PASS"], {"A": False, "C": True, "STOCK_D1": True, "STOCK_D2": True, "C_D1": True, "C_D2": True})
        self.assertEqual(b["STOCK_D1"]["baseline_source"][:33], "v1 build/cord_rhythm.json per_see")
        self.assertEqual(b["C_D1"]["baseline_source"], "BASELINE_C of this protocol")

    def test_extras_are_reported(self):
        r = self.res["per_run"]["C"]["DRIVE"]["0"]
        self.assertTrue(r["m1d"]["band_peak_is_dominant"])
        self.assertAlmostEqual(r["dominant_hz"], 10.0, delta=0.6)
        self.assertEqual(sorted(r["lr_zero_lag_corr"]), ["T1", "T2", "T3"])
        self.assertLess(r["lr_zero_lag_corr"]["T1"], 0.0)       # anti-phase: negative at zero lag
        self.assertEqual(sorted(r["dn_saturation"]), ["DNa01", "DNa02"])
        self.assertAlmostEqual(r["dn_saturation"]["DNa01"]["mean"], 350.0 / 150.0)
        self.assertEqual(r["resource_mean_at_end"]["driven"], 0.25)
        self.assertNotIn("resource_mean_at_end", self.res["per_run"]["A"]["DRIVE"]["0"])
        self.assertEqual(sorted(self.res["per_run"]["STOCK_D2"]["DRIVE"]["3"]["dn_saturation"]), ["DNb08"])
        s = self.res["blocks"]["C"]["summary"]["DRIVE"]
        self.assertEqual(s["resource_mean_at_end"]["leg_mn"], 0.25)
        self.assertEqual(len(s["dominant_hz"]), 6)
        self.assertEqual(sorted(s["dn_rates_hz_mean_all_recorded"]), sorted(v2.RECORD_TYPES))

    def test_json_schema(self):
        keys = ["stage", "question", "PASS", "STRICT", "evidence_rule", "gate_g0", "p_star", "stopped", "protocol",
                "blocks", "constants", "v2_constants", "model", "provenance", "v1", "per_run"]
        self.assertEqual([k for k in self.res if not k.startswith("_")], keys)
        self.assertEqual(self.res["constants"], rh.CONSTANTS)
        self.assertEqual(self.res["v2_constants"], v2.V2_CONSTANTS)
        self.assertEqual(self.res["model"]["properties"]["A"]["delay"]["on"], True)
        self.assertEqual(self.res["model"]["properties"]["C"]["depress"]["on"], True)
        self.assertEqual(self.res["provenance"]["n_runs"], 85)
        self.assertEqual(self.res["provenance"]["recorded_neurons"], 708 + 16)
        for k, ob in self.res["blocks"].items():
            for f in ("model", "switches", "driver", "driver_types", "driven_cells", "conditions", "seeds", "complete",
                      "baseline_source", "props", "verdicts", "PASS", "strict", "STRICT", "score", "summary"):
                self.assertIn(f, ob, (k, f))
            for c in ob["conditions"]:
                self.assertEqual(sorted(int(s) for s in self.res["per_run"][k][c]), list(rh.SEEDS), (k, c))
        self.assertEqual(sorted(int(s) for s in self.res["per_run"]["G0"]["DRIVE"]), [0])

    def test_verdicts_re_derive_from_per_run(self):
        base = {int(s): r for s, r in self.res["per_run"]["C"]["BASELINE"].items()}
        for k in ("C_D1", "C_D2"):
            per_seed = {"DRIVE": {int(s): r for s, r in self.res["per_run"][k]["DRIVE"].items()},
                        "SCRAMBLED": {int(s): r for s, r in self.res["per_run"][k]["SCRAMBLED"].items()},
                        "BASELINE": base}
            v = rh.verdicts(per_seed)
            self.assertEqual(v["PASS"], self.res["blocks"][k]["PASS"])
            self.assertEqual(v["m1"], self.res["blocks"][k]["verdicts"]["m1"])
        self.assertEqual(v2.best_property({P: self.res["blocks"][P]["verdicts"] for P in v2.PROPERTIES})["property"], "C")

    def test_analyze_reproduces_itself_and_the_written_file(self):
        a, b = self.tmp / "a.json", self.tmp / "b.json"
        v2.write_result(self.res, a)
        v2.write_result(v2.analyze(self.spikes), b)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertGreater(a.stat().st_size, 10000)
        back = json.loads(a.read_text(encoding="utf-8"))
        self.assertEqual(back["PASS"], self.res["PASS"])
        self.assertNotIn("_series", back)

    def test_figure_renders(self):
        p = v2.figure(self.res, self.tmp / "fig.png")
        self.assertTrue(p.exists())
        self.assertGreater(p.stat().st_size, 20000)

    def test_v1_result_is_read_not_rewritten(self):
        if self.v1_before[0] is None:
            self.skipTest("build/cord_rhythm.json not produced yet")
        self.assertEqual(rh.RESULT.read_bytes(), self.v1_before[0])
        self.assertEqual(rh.SPIKES.read_bytes(), self.v1_before[1])
        v1 = json.loads(rh.RESULT.read_text(encoding="utf-8"))
        self.assertEqual(self.res["v1"]["PASS"], v1["PASS"])
        self.assertEqual(self.res["v1"]["m1_drive_seeds_passing"], v1["verdicts"]["m1"]["drive_seeds_passing"])
        self.assertEqual(self.res["v1"]["m4_scrambled_seeds_failing"], v1["verdicts"]["m4"]["scrambled_seeds_failing"])
        self.assertEqual(self.res["v1"]["score"], list(v2.score(v1["verdicts"])))
        self.assertEqual(self.res["v1"]["baseline_m1_passed_per_seed"],
                         {s: r["m1"]["passed"] for s, r in v1["per_seed"]["BASELINE"].items()})
        self.assertEqual(self.res["blocks"]["STOCK_D1"]["verdicts"]["m4"]["baseline_seeds_failing"],
                         sum(not r["m1"]["passed"] for r in v1["per_seed"]["BASELINE"].values()))

    def test_log_written(self):
        text = self.log.read_text(encoding="utf-8")
        self.assertIn("G0 gate: PASSED", text)
        self.assertIn("P* = C", text)
        self.assertEqual(text.count(" seed "), 85)


class TestRunnerStops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = _groups()
        cls.tmp = Path(tempfile.mkdtemp(prefix="cord_v2_stop_"))
        cls.ref = cls.tmp / "ref.npz"
        _reference_from(FakeBrain(cls.groups), cls.groups, cls.ref)

    def test_gate_failure_stops_before_any_property_run(self):
        fake = FakeBrain(self.groups)
        s, n = _reference_from(FakeBrain(self.groups), self.groups, self.tmp / "wrong.npz")
        np.savez_compressed(self.tmp / "wrong.npz", DRIVE__s0__steps=s[:-1], DRIVE__s0__neurons=n[:-1],
                            recorded_indices=np.load(self.ref)["recorded_indices"])
        out = self.tmp / "gate_fail.npz"
        with self.assertRaises(v2.ProtocolStop):
            v2.run_all(open_brain_fn=lambda: fake, out_path=out, gate_reference=self.tmp / "wrong.npz", log_path=None)
        self.assertEqual(len(fake.calls), 2)
        res = v2.analyze(out)
        self.assertFalse(res["gate_g0"]["passed"])
        self.assertTrue(res["stopped"]["stopped"])
        self.assertIn("G0 failed", res["stopped"]["reason"])
        self.assertEqual(res["provenance"]["n_runs"], 1)
        self.assertEqual(set(res["PASS"].values()), {None})
        self.assertIsNone(res["p_star"])
        v2.write_result(res, self.tmp / "gate_fail.json")
        v2.figure(res, self.tmp / "gate_fail.png")

    def test_a_run_over_budget_stops_the_protocol(self):
        fake = FakeBrain(self.groups)
        # clock calls: rewire start, rewire end, run start, run end -> the first run takes 100 s
        ticks = iter([0.0, 0.0, 0.0, 100.0] + [100.0] * 100)
        out = self.tmp / "budget.npz"
        with self.assertRaises(v2.ProtocolStop) as cm:
            v2.run_all(open_brain_fn=lambda: fake, out_path=out, gate_reference=self.ref, log_path=None,
                       clock=lambda: next(ticks))
        self.assertIn("budget guard", str(cm.exception))
        self.assertEqual(len(fake.calls), 2)
        stop = json.loads(str(np.load(out, allow_pickle=False)["stop_json"]))
        self.assertEqual(stop["after_run"], ["G0", "DRIVE", 0])

    def test_a_wrong_graph_is_refused_before_running(self):
        fake = FakeBrain(self.groups)
        fake.types[46] = "DNg101"
        with self.assertRaises(KeyError):
            v2.run_all(open_brain_fn=lambda: fake, out_path=self.tmp / "never.npz", gate_reference=self.ref, log_path=None)
        self.assertEqual(fake.calls, [])
        self.assertFalse((self.tmp / "never.npz").exists())


class TestResultFile(unittest.TestCase):
    """The real result, once it exists: re-derivable, and its P* the rule's."""

    @classmethod
    def setUpClass(cls):
        if not v2.RESULT.exists():
            raise unittest.SkipTest("build/cord_v2_rhythm.json not produced yet")
        cls.res = json.loads(v2.RESULT.read_text(encoding="utf-8"))

    def test_constants_written_are_the_modules(self):
        self.assertEqual(self.res["constants"], json.loads(json.dumps(rh.CONSTANTS)))
        self.assertEqual(self.res["v2_constants"], json.loads(json.dumps(v2.V2_CONSTANTS)))
        self.assertEqual(self.res["protocol"]["frozen_commit"], v2.PROTOCOL_COMMIT)

    def test_verdicts_re_derive_and_p_star_is_the_rules(self):
        if self.res["stopped"]["stopped"]:
            self.skipTest(f"the protocol stopped: {self.res['stopped']['reason']}")
        blocks = self.res["blocks"]
        for k, ob in blocks.items():
            self.assertTrue(ob["complete"], k)
            drive = {int(s): r for s, r in self.res["per_run"][k]["DRIVE"].items()}
            scr = {int(s): r for s, r in self.res["per_run"][k]["SCRAMBLED"].items()}
            if ob["baseline_source"].startswith("v1"):
                v1 = json.loads(rh.RESULT.read_text(encoding="utf-8"))
                base = {int(s): {"m1": {"passed": r["m1"]["passed"]}} for s, r in v1["per_seed"]["BASELINE"].items()}
            else:
                base = {int(s): r for s, r in self.res["per_run"][ob["model"]]["BASELINE"].items()}
            v = rh.verdicts({"DRIVE": drive, "SCRAMBLED": scr, "BASELINE": base})
            self.assertEqual(v["PASS"], ob["PASS"], k)
            self.assertEqual(v["m1"], ob["verdicts"]["m1"], k)
            self.assertEqual(v["m4"], ob["verdicts"]["m4"], k)
            self.assertEqual(v2.strict(v, drive)["STRICT"], ob["STRICT"], k)
            self.assertEqual(list(v2.score(v)), ob["score"], k)
        p = v2.best_property({P: blocks[P]["verdicts"] for P in v2.PROPERTIES})
        self.assertEqual(p["property"], self.res["p_star"]["property"])
        self.assertTrue(self.res["p_star"]["agrees_with_run_time_decision"])
        self.assertEqual(list(blocks), v2.verdict_blocks(p["property"]))
        self.assertEqual(self.res["provenance"]["n_runs"], 85)

    def test_gate_and_v1_side_by_side(self):
        self.assertTrue(self.res["gate_g0"]["passed"] or self.res["stopped"]["stopped"])
        if rh.RESULT.exists():
            v1 = json.loads(rh.RESULT.read_text(encoding="utf-8"))
            self.assertEqual(self.res["v1"]["PASS"], v1["PASS"])
            self.assertEqual(self.res["v1"]["score"], [False, 1, 0, 6])


if __name__ == "__main__":
    unittest.main()
