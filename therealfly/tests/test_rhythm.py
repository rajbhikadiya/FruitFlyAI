"""
Stage 1 checks, written before the cord was run, on synthetic spike trains
and a toy wiring: the scramble preserves what it must and changes what it
should; M1 passes a 10 Hz train and fails Poisson and silence; the phase
statistic reads anti-phase pairs as 180 degrees and in-phase pairs as 0;
the verdict rule is the preregistered one. The checks on the real result
file only run once build/cord_rhythm.json exists, and re-derive the verdict
from the per-seed metrics written there. No brain is ever loaded.

Added after the first result (2026-09-13), with the two corrections they
pin: the band's short-lag edge admits nothing faster than 15 Hz, and a
phase is only reported at a strict local maximum of the cross-correlation
(a monotone cross-correlation is "no peak", not "anti-phase"). The model
description written to the json is checked against the code that built the
graph and the simulator when the sibling checkout is present.
"""
import importlib.util
import json
import unittest

import numpy as np

from cord import rhythm as rh


def periodic_train(hz, n_steps, rng, spikes_per_burst=40, jitter_steps=15, dt_ms=rh.DT_MS):
    """A population bursting once per period with Gaussian jitter around each burst."""
    period = int(round(1000.0 / hz / dt_ms))
    steps = []
    for centre in range(period // 2, n_steps, period):
        s = centre + rng.normal(0, jitter_steps, spikes_per_burst).round().astype(int)
        steps.append(s[(s >= 0) & (s < n_steps)])
    return np.concatenate(steps)


class TestScramble(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import scipy.sparse as sp
        rng = np.random.default_rng(7)
        n = 300
        A = sp.random(n, n, density=0.05, random_state=42, format="csc", data_rvs=lambda k: rng.normal(size=k))
        cls.n = n
        cls.indptr, cls.indices, cls.data = A.indptr, A.indices.astype(np.int32), A.data
        cls.vnc = np.zeros(n, dtype=bool)
        cls.vnc[150:] = True

    def _cols(self, indices):
        return [indices[self.indptr[j]: self.indptr[j + 1]] for j in range(self.n)]

    def test_out_degree_and_weight_per_presynaptic_neuron_preserved(self):
        new = rh.scramble_vnc_targets(self.indices, self.vnc, seed=0)
        self.assertEqual(new.shape, self.indices.shape)
        self.assertEqual(new.dtype, self.indices.dtype)
        # out-degree is the column's entry count; weights live in data, untouched by construction
        for j in range(self.n):
            a, b = self.indptr[j], self.indptr[j + 1]
            self.assertEqual(b - a, b - a)
            self.assertEqual(int(self.vnc[self.indices[a:b]].sum()), int(self.vnc[new[a:b]].sum()), j)

    def test_targets_stay_within_vnc_and_non_vnc_entries_untouched(self):
        new = rh.scramble_vnc_targets(self.indices, self.vnc, seed=3)
        was_vnc = self.vnc[self.indices]
        self.assertTrue(np.all(self.vnc[new[was_vnc]]))
        self.assertTrue(np.array_equal(new[~was_vnc], self.indices[~was_vnc]))
        # the multiset of VNC targets (in-degree in entries) is preserved
        self.assertTrue(np.array_equal(np.sort(new[was_vnc]), np.sort(self.indices[was_vnc])))

    def test_every_seed_different_and_reproducible(self):
        outs = [rh.scramble_vnc_targets(self.indices, self.vnc, seed=s) for s in rh.SEEDS]
        for i in range(len(outs)):
            self.assertFalse(np.array_equal(outs[i], self.indices), i)
            for k in range(i + 1, len(outs)):
                self.assertFalse(np.array_equal(outs[i], outs[k]), (i, k))
        self.assertTrue(np.array_equal(outs[2], rh.scramble_vnc_targets(self.indices, self.vnc, seed=2)))

    def test_input_not_modified(self):
        before = self.indices.copy()
        rh.scramble_vnc_targets(self.indices, self.vnc, seed=1)
        self.assertTrue(np.array_equal(before, self.indices))

    def test_vnc_mask_definition(self):
        sc = np.array(["vnc_intrinsic", "vnc_motor", "ascending_neuron", "sensory_ascending",
                       "descending_neuron", "cb_intrinsic", "ol_intrinsic", "", "sensory_descending"])
        m = rh.vnc_mask(sc)
        self.assertEqual(m.tolist(), [True, True, True, True, False, False, False, False, False])


class TestM1(unittest.TestCase):
    def test_binning_keeps_every_spike_in_window(self):
        steps = np.array([0, 9, 10, 7499, 7500, -1])
        c = rh.bin_counts(steps, rh.DRIVE_STEPS)
        self.assertEqual(len(c), 750)
        self.assertEqual(c.sum(), 4)
        self.assertEqual(c[0], 2)
        self.assertEqual(c[1], 1)
        self.assertEqual(c[-1], 1)

    def test_band_lags_cover_5_to_15_hz_and_nothing_faster(self):
        # post-result correction: the first analysis rounded 33.3 down to 33 bins = 15.15 Hz
        lo, hi = rh.band_lags()
        self.assertEqual((lo, hi), (34, 100))
        for k in range(lo, hi + 1):
            hz = 1000.0 / (k * rh.BIN_MS)
            self.assertTrue(rh.BAND_HZ[0] <= hz <= rh.BAND_HZ[1], (k, hz))
        self.assertGreater(1000.0 / ((lo - 1) * rh.BIN_MS), rh.BAND_HZ[1])
        self.assertLess(1000.0 / ((hi + 1) * rh.BIN_MS), rh.BAND_HZ[0])

    def test_ten_hz_periodic_train_passes(self):
        rng = np.random.default_rng(0)
        steps = periodic_train(10.0, rh.DRIVE_STEPS, rng)
        m = rh.m1_rhythm(rh.bin_counts(steps, rh.DRIVE_STEPS), seed=0)
        self.assertTrue(m["evaluable"])
        self.assertTrue(m["passed"], m)
        self.assertAlmostEqual(m["peak_hz"], 10.0, delta=0.6)
        self.assertGreater(m["peak_height"], m["threshold"])

    def test_seven_hz_and_fourteen_hz_are_in_band(self):
        for hz in (7.0, 14.0):
            rng = np.random.default_rng(1)
            m = rh.m1_rhythm(rh.bin_counts(periodic_train(hz, rh.DRIVE_STEPS, rng), rh.DRIVE_STEPS), seed=1)
            self.assertTrue(m["passed"], (hz, m))
            self.assertAlmostEqual(m["peak_hz"], hz, delta=0.8)

    def test_poisson_train_fails(self):
        rng = np.random.default_rng(0)
        fails = 0
        for seed in range(5):
            n = 40 * 15  # same mean count as the 10 Hz train
            steps = rng.integers(0, rh.DRIVE_STEPS, size=n)
            m = rh.m1_rhythm(rh.bin_counts(steps, rh.DRIVE_STEPS), seed=seed)
            fails += int(not m["passed"])
        self.assertGreaterEqual(fails, 4)   # a 5 % false-positive rate is the design

    def test_silent_and_single_spike_are_not_evaluable(self):
        m = rh.m1_rhythm(rh.bin_counts(np.array([], dtype=int), rh.DRIVE_STEPS), seed=0)
        self.assertFalse(m["evaluable"])
        self.assertFalse(m["passed"])
        m = rh.m1_rhythm(np.zeros(750), seed=0)
        self.assertFalse(m["passed"])

    def test_monotonic_trend_has_no_local_max_and_fails(self):
        # a ramp has a monotonically falling autocorrelation: band max at the edge, no peak
        counts = np.linspace(0, 20, 750).round()
        m = rh.m1_rhythm(counts, seed=0)
        self.assertTrue(m["evaluable"])
        self.assertFalse(m["passed"])
        self.assertIsNone(m["peak_lag_bins"])

    def test_surrogates_are_deterministic_per_seed(self):
        rng = np.random.default_rng(3)
        c = rh.bin_counts(periodic_train(10.0, rh.DRIVE_STEPS, rng), rh.DRIVE_STEPS)
        a = rh.m1_rhythm(c, seed=4)
        b = rh.m1_rhythm(c, seed=4)
        self.assertEqual(a["threshold"], b["threshold"])
        self.assertNotEqual(a["threshold"], rh.m1_rhythm(c, seed=5)["threshold"])


class TestPhase(unittest.TestCase):
    def _pair(self, offset_ms, hz=10.0, seed=0):
        rng = np.random.default_rng(seed)
        a = periodic_train(hz, rh.DRIVE_STEPS, rng)
        b = periodic_train(hz, rh.DRIVE_STEPS, rng) + int(round(offset_ms / rh.DT_MS))
        b = b[(b >= 0) & (b < rh.DRIVE_STEPS)]
        P = int(round(1000.0 / hz / rh.BIN_MS))
        return rh.bin_counts(a, rh.DRIVE_STEPS), rh.bin_counts(b, rh.DRIVE_STEPS), P

    def test_antiphase_pair_reads_180(self):
        a, b, P = self._pair(50.0)
        r = rh.antiphase(a, b, P)
        self.assertTrue(r["evaluable"])
        self.assertAlmostEqual(r["phase_deg"], 180.0, delta=15.0)
        self.assertTrue(r["passed"])
        self.assertLess(r["zero_lag_value"], 0.0)

    def test_negative_offset_reads_near_180_too(self):
        a, b, P = self._pair(-50.0, seed=2)
        r = rh.antiphase(a, b, P)
        self.assertTrue(r["passed"], r["phase_deg"])

    def test_in_phase_pair_reads_0_and_fails(self):
        a, b, P = self._pair(0.0, seed=1)
        r = rh.antiphase(a, b, P)
        self.assertLess(min(r["phase_deg"], 360.0 - r["phase_deg"]), 15.0)
        self.assertFalse(r["passed"])

    def test_quarter_cycle_reads_90_and_fails(self):
        a, b, P = self._pair(25.0, seed=3)
        r = rh.antiphase(a, b, P)
        self.assertAlmostEqual(r["phase_deg"], 90.0, delta=15.0)
        self.assertFalse(r["passed"])

    def test_silent_population_not_evaluable(self):
        a, _, P = self._pair(50.0)
        r = rh.antiphase(a, np.zeros_like(a), P)
        self.assertFalse(r["evaluable"])
        self.assertFalse(r["passed"])

    def test_monotone_crosscorr_has_no_peak_and_is_not_evaluable(self):
        # two Gaussian bumps 100 bins apart: the cross-correlation rises monotonically
        # across a 33-bin window toward a peak far outside it. The first analysis read
        # the window's edge as "anti-phase at 175 degrees"; a monotone function has no phase.
        t = np.arange(750, dtype=float)
        a = np.exp(-0.5 * ((t - 300.0) / 60.0) ** 2)
        b = np.exp(-0.5 * ((t - 400.0) / 60.0) ** 2)
        P = 33
        r = rh.antiphase(a, b, P)
        self.assertFalse(r["evaluable"])
        self.assertFalse(r["passed"])
        self.assertIn("no strict local maximum", r["reason"])
        self.assertIsNone(r["phase_deg"])
        self.assertEqual(r["window_argmax_lag_bins"], P // 2)      # what the old rule would have used
        self.assertEqual(r["candidate_lags_bins"], [-17, 17])       # ceil(33/2)
        self.assertEqual(len(r["crosscorr"]), 2 * 18 + 1)           # one lag beyond each end

    def test_odd_period_antiphase_pair_reads_180(self):
        # 11 Hz: P = round(45.45) = 45 bins, so half a period falls between two bins;
        # the candidate window is widened by one bin so the peak is not lost at the edge
        a, b, P = self._pair(1000.0 / 11.0 / 2.0, hz=11.0, seed=4)
        self.assertEqual(P % 2, 1)
        r = rh.antiphase(a, b, P)
        self.assertTrue(r["evaluable"], r.get("reason"))
        self.assertTrue(r["passed"], r["phase_deg"])
        self.assertAlmostEqual(r["phase_deg"], 180.0, delta=15.0)
        self.assertTrue(r["peak_is_local_max"])
        self.assertTrue(r["peak_positive"])

    def test_every_reported_phase_sits_on_a_strict_local_maximum(self):
        for off in (0.0, 25.0, 50.0, -50.0):
            a, b, P = self._pair(off, seed=5)
            r = rh.antiphase(a, b, P)
            self.assertTrue(r["evaluable"], off)
            c = r["crosscorr"]
            i = r["lag_bins"] + (len(c) - 1) // 2
            self.assertTrue(0 < i < len(c) - 1, off)
            self.assertTrue(c[i] > c[i - 1] and c[i] > c[i + 1], off)

    def test_crosscorr_sign_convention(self):
        # b is a delayed by 3 bins -> corr(a(t), b(t+tau)) peaks at tau = +3
        rng = np.random.default_rng(0)
        a = rng.normal(size=500)
        b = np.roll(a, 3)
        c = rh.crosscorr(a, b, 10)
        self.assertEqual(int(np.argmax(c)) - 10, 3)
        self.assertAlmostEqual(c.max(), 1.0, delta=0.05)


def _fake(m1_pass, m2=(True, True, True), m3=True):
    return {"m1": {"passed": m1_pass},
            "m2": {seg: {"passed": ok} for seg, ok in zip(rh.LEGS, m2)},
            "m3": {joint: {f"{leg}{side}": {"passed": m3} for leg in rh.LEGS for side in rh.SIDES}
                   for joint in (rh.M3_JOINT, rh.M3_SECONDARY_JOINT)}}


class TestVerdict(unittest.TestCase):
    def _per_seed(self, drive, scrambled, baseline):
        return {"DRIVE": {s: r for s, r in enumerate(drive)},
                "SCRAMBLED": {s: r for s, r in enumerate(scrambled)},
                "BASELINE": {s: r for s, r in enumerate(baseline)}}

    def test_clean_pass(self):
        v = rh.verdicts(self._per_seed([_fake(True)] * 6, [_fake(False)] * 6, [_fake(False)] * 6))
        self.assertTrue(v["PASS"])
        self.assertEqual(v["m1"]["drive_seeds_passing"], 6)
        self.assertEqual(v["m2"]["segments_passing"], 3)

    def test_five_of_six_and_two_segments_is_enough(self):
        drive = [_fake(True, m2=(True, True, False))] * 5 + [_fake(False, m2=(False, False, False))]
        v = rh.verdicts(self._per_seed(drive, [_fake(False)] * 5 + [_fake(True)], [_fake(False)] * 6))
        self.assertTrue(v["PASS"])
        self.assertEqual(v["m2"]["segments_passing"], 2)
        self.assertEqual(v["m4"]["scrambled_seeds_failing"], 5)

    def test_four_of_six_m1_fails(self):
        drive = [_fake(True)] * 4 + [_fake(False)] * 2
        v = rh.verdicts(self._per_seed(drive, [_fake(False)] * 6, [_fake(False)] * 6))
        self.assertFalse(v["PASS"])
        self.assertFalse(v["m1"]["passed"])

    def test_scrambled_rhythm_kills_it(self):
        v = rh.verdicts(self._per_seed([_fake(True)] * 6, [_fake(True)] * 2 + [_fake(False)] * 4, [_fake(False)] * 6))
        self.assertFalse(v["PASS"])
        self.assertFalse(v["m4"]["passed"])

    def test_baseline_rhythm_kills_it(self):
        v = rh.verdicts(self._per_seed([_fake(True)] * 6, [_fake(False)] * 6, [_fake(False)] * 5 + [_fake(True)]))
        self.assertFalse(v["PASS"])

    def test_one_segment_only_fails_m2(self):
        v = rh.verdicts(self._per_seed([_fake(True, m2=(True, False, False))] * 6, [_fake(False)] * 6, [_fake(False)] * 6))
        self.assertFalse(v["PASS"])
        self.assertEqual(v["m2"]["segments_passing"], 1)

    def test_m3_does_not_gate(self):
        v = rh.verdicts(self._per_seed([_fake(True, m3=False)] * 6, [_fake(False)] * 6, [_fake(False)] * 6))
        self.assertTrue(v["PASS"])
        self.assertFalse(v["m3"]["passed"])


class TestPopulations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rh.MOTOR_MAP.exists():
            raise unittest.SkipTest("build/motor_map.json not built")
        cls.groups = rh.leg_groups(json.loads(rh.MOTOR_MAP.read_text(encoding="utf-8")))

    def test_leg_side_groups_partition_all_leg_mns(self):
        parts = [self.groups[f"{leg}{side}"] for leg in rh.LEGS for side in rh.SIDES]
        self.assertEqual(sum(len(p) for p in parts), len(self.groups["all"]))
        self.assertEqual(len(self.groups["all"]), 381)
        self.assertTrue(np.array_equal(np.sort(np.concatenate(parts)), self.groups["all"]))

    def test_m3_pools_non_empty_on_both_joints(self):
        for joint in (rh.M3_JOINT, rh.M3_SECONDARY_JOINT):
            for leg in rh.LEGS:
                for side in rh.SIDES:
                    for grp in ("flexor", "extensor"):
                        self.assertGreater(len(self.groups[f"{leg}{side}/{joint}/{grp}"]), 0, (joint, leg, side, grp))


class TestResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rh.RESULT.exists():
            raise unittest.SkipTest("build/cord_rhythm.json not produced yet")
        cls.res = json.loads(rh.RESULT.read_text(encoding="utf-8"))

    def test_verdict_re_derives_from_per_seed_metrics(self):
        per_seed = {c: {int(s): r for s, r in d.items()} for c, d in self.res["per_seed"].items()}
        v = rh.verdicts(per_seed)
        self.assertEqual(v["PASS"], self.res["PASS"])
        self.assertEqual(v["m1"], self.res["verdicts"]["m1"])
        self.assertEqual(v["m4"], self.res["verdicts"]["m4"])

    def test_constants_written_are_the_preregistered_ones(self):
        self.assertEqual(self.res["constants"], json.loads(json.dumps(rh.CONSTANTS)))
        self.assertEqual(sorted(self.res["per_seed"]), sorted(rh.CONDITIONS))
        for c in rh.CONDITIONS:
            self.assertEqual(sorted(int(s) for s in self.res["per_seed"][c]), list(rh.SEEDS))

    def test_baseline_is_silent_from_rest(self):
        # no drive, no spontaneous activity in this model: every BASELINE seed must be silent
        for s, r in self.res["per_seed"]["BASELINE"].items():
            self.assertEqual(r["leg_mn_spikes"], 0, s)
            self.assertFalse(r["m1"]["passed"], s)

    def test_m1_peaks_lie_inside_the_band_as_written(self):
        for cond in rh.CONDITIONS:
            for s, r in self.res["per_seed"][cond].items():
                hz = r["m1"]["peak_hz"]
                if hz is not None:
                    self.assertTrue(rh.BAND_HZ[0] <= hz <= rh.BAND_HZ[1], (cond, s, hz))

    def test_every_reported_phase_is_an_interior_peak(self):
        # M2 and M3: a phase is only reported where the stored cross-correlation has a
        # strict local maximum; an entry with no peak carries no phase
        n_checked = 0
        n_not_evaluable = {"DRIVE": 0, "SCRAMBLED": 0}
        for cond in n_not_evaluable:
            for s, r in self.res["per_seed"][cond].items():
                entries = list(r["m2"].values()) + [e for j in r["m3"].values() for e in j.values()]
                for a in entries:
                    if a["evaluable"]:
                        c = a["crosscorr"]
                        i = a["lag_bins"] + (len(c) - 1) // 2
                        self.assertTrue(0 < i < len(c) - 1, (cond, s))
                        self.assertTrue(c[i] > c[i - 1] and c[i] > c[i + 1], (cond, s))
                        n_checked += 1
                    else:
                        # silent pool, no period, or no peak: no phase, never a pass
                        self.assertIsNone(a.get("phase_deg"))
                        self.assertFalse(a["passed"])
                        n_not_evaluable[cond] += 1
        self.assertGreater(n_checked, 0)
        v = self.res["verdicts"]
        self.assertEqual(n_not_evaluable["DRIVE"],
                         sum(x["seeds_not_evaluable"] for x in v["m2"]["segments"].values())
                         + sum(x["seeds_not_evaluable"] for j in v["m3"]["joints"].values() for x in j["legs"].values()))

    def test_model_and_corrections_are_written(self):
        self.assertEqual(self.res["model"], json.loads(json.dumps(rh.MODEL)))
        self.assertEqual(self.res["post_result_corrections"], json.loads(json.dumps(rh.CORRECTIONS)))


class TestModelDescription(unittest.TestCase):
    """
    rh.MODEL is what README stage 1 calls "what the model is not". It is a
    copy of numbers that live in the sibling checkout's code, so it is held
    to that code here; the check is skipped where the checkout is absent.
    """
    @classmethod
    def setUpClass(cls):
        bg = rh.FLYBRAIN_ROOT / "build_graph.py"
        fs = rh.FLYBRAIN_ROOT / "flysim.py"
        if not (bg.exists() and fs.exists()):
            raise unittest.SkipTest("sibling flybrain checkout not present")

        def load(path, name):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)   # defines constants and classes; main() is guarded
            return mod

        cls.bg = load(bg, "flybrain_build_graph")
        cls.fs = load(fs, "flybrain_flysim")

    def test_graph_build_constants(self):
        self.assertEqual(rh.MODEL["min_synapses_per_pair"], self.bg.MIN_SYN)
        self.assertEqual(rh.MODEL["mv_per_synapse"], self.bg.MV_PER_SYNAPSE)
        self.assertEqual(dict(rh.MODEL["sign_by_transmitter"]), {k: float(v) for k, v in self.bg.SIGN.items()})

    def test_lif_parameters_one_set_for_every_neuron(self):
        p = self.fs.Params
        m = rh.MODEL["lif_params_identical_for_every_neuron"]
        self.assertEqual((m["v_rest_mv"], m["v_thresh_mv"], m["v_reset_mv"], m["tau_m_ms"], m["refractory_ms"], m["dt_ms"]),
                         (p.v_rest, p.v_thresh, p.v_reset, p.tau_m, p.refractory, p.dt))
        self.assertEqual(rh.DT_MS, p.dt)


if __name__ == "__main__":
    unittest.main()
