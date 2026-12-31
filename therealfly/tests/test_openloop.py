"""
Stage 2 runner checks, on fakes: no brain is loaded, no MuJoCo model is
built, nothing here touches the sibling data. The FakeBrain echoes its
drive as rates and carries state as a call counter, so the timing rule
(50 LIF steps per 10 ms physics step, state chained within a trial and
reset between trials) is checked to the call. The FakeBody has first-order
joints and a programmable height and tibia trajectory, so each metric is
checked on a case built to pass and one built to fail, before any real
number exists. Run: py -m pytest -q tests/test_openloop.py
"""
import json
import tempfile
import types
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np

from body import openloop as ol
from body import render as rd

LEG6 = ol.LEG6


# ---- fakes ----------------------------------------------------------------------

class FakeBrain:
    """
    Rates echo the drive: a recorded neuron fires at the Hz it is driven
    at, 0 otherwise. State is a call counter, so a test can see whether the
    runner chained windows or restarted. Carries the arrays the SCRAMBLED
    wiring needs (a tiny random CSC graph, half brain, half VNC).
    """

    def __init__(self, n=64, dt_ms=0.2, seed=0):
        self.n = n
        self.p = types.SimpleNamespace(dt=dt_ms)
        t = np.array(["cell"] * n, dtype="<U8")
        t[[3, 5]] = "DNa01"
        t[[7, 9]] = "DNa02"
        self.types = t
        sc = np.array(["cb_intrinsic"] * (n // 2) + ["vnc_intrinsic"] * (n // 2 - 8) + ["vnc_motor"] * 8, dtype="<U16")
        self.superclass = sc
        rng = np.random.default_rng(seed)
        counts = rng.integers(0, 8, size=n)
        self.indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.indices = rng.integers(0, n, size=int(counts.sum())).astype(np.int32)
        self.wdata = rng.random(len(self.indices)).astype(np.float32)
        self.calls = []
        self.last_drive = None

    def run(self, drive, steps, gains=None, record=None, seed=0, spike_log=False, state=None):
        self.calls.append(OrderedDict(steps=int(steps), state=None if state is None else int(state["calls"]),
                                      seed=int(seed), indices=self.indices))
        self.last_drive = dict(drive)
        rate = np.zeros(self.n)
        for k, r in drive.items():
            rate[np.asarray(k, dtype=np.int64)] = float(r)
        out = {name: rate[np.asarray(idx, dtype=np.int64)] for name, idx in (record or {}).items()}
        out["_total_hz"] = float(rate.mean())
        out["_spikes_per_sec"] = float(rate.sum())
        out["_fired"] = np.flatnonzero(rate)
        out["_state"] = {"calls": (0 if state is None else int(state["calls"])) + 1,
                         "v": np.zeros(self.n, np.float32), "refr": np.zeros(self.n, np.int32), "rng": None}
        return out


class FakeBody:
    """
    Twelve first-order joints (femur, tibia per leg; ctrl in -1..1 is a
    target of 1.5 * ctrl rad, tau 50 ms), a height that stands or sinks
    (tau 1 s), a tibia that can oscillate at osc_hz or jitter with white
    noise, a forward velocity, and a coloured frame from render().
    """

    def __init__(self, mode="stands", tau_s=0.05, seed=0, height0=0.132, osc_hz=8.0, osc_amp=0.3,
                 noise_sd=0.0, forward_cm_s=0.0):
        self.mode, self.tau, self.seed, self.h0 = mode, tau_s, seed, height0
        self.osc_hz, self.osc_amp, self.noise_sd, self.forward = osc_hz, osc_amp, noise_sd, forward_cm_s
        self.names = [f"{kind}_{leg}" for leg in LEG6 for kind in ("femur", "tibia")]
        self.n_reset = 0
        self.reset()

    def reset(self):
        self.n_reset += 1
        self.t = 0.0
        self.q = np.zeros(len(self.names))
        self.qd = np.zeros(len(self.names))
        self.target = np.zeros(len(self.names))
        self.xy = np.zeros(2)
        self.rng = np.random.default_rng(self.seed)

    def joints(self):
        out = []
        for n in self.names:
            kind, leg, side = n.split("_")
            # side as the coupling's Body contract spells it (L/R); leg_of must read it
            out.append(OrderedDict(name=n, actuator=n, ctrl_range=(-1.0, 1.0), axis=(0.0, 1.0, 0.0), leg=leg,
                                   side=side[0].upper(), joint_type="femur-tibia" if kind == "tibia" else "coxa-trochanter",
                                   dof="extend", rest=0.0, range=(-1.5, 1.5)))
        return out

    def set_ctrl(self, ctrl):
        for name, v in ctrl.items():
            if name in self.names:
                self.target[self.names.index(name)] = 1.5 * float(np.clip(v, -1, 1))

    def step(self, dt):
        self.t += dt
        q_prev = self.q.copy()
        self.q += (self.target - self.q) * dt / self.tau
        if self.mode in ("oscillates", "jitters"):
            for i, leg in enumerate(LEG6):
                j = self.names.index(f"tibia_{leg}")
                noise = self.rng.normal(0.0, self.noise_sd) if self.noise_sd > 0 else 0.0
                if self.mode == "oscillates":
                    self.q[j] = self.osc_amp * np.sin(2 * np.pi * self.osc_hz * self.t + i * np.pi / 3) + noise
                else:
                    self.q[j] = noise
        self.qd = (self.q - q_prev) / dt
        self.xy[0] += self.forward * dt

    def height(self):
        return self.h0 if self.mode != "sinks" else self.h0 * np.exp(-self.t / 1.0)

    def state(self):
        h = self.height()
        return OrderedDict(
            joint_angles=OrderedDict(zip(self.names, self.q.tolist())),
            joint_velocities=OrderedDict(zip(self.names, self.qd.tolist())),
            # keyed "T1L".."T3R" as the coupling's Body contract says; the runner normalises
            contacts=OrderedDict((leg[:2] + leg[3].upper(), 1.0 if h > 0.5 * self.h0 else 0.0) for leg in LEG6),
            body_height=float(h), body_pitch=0.0, body_roll=0.0,
            xy_position=self.xy.copy(), forward_velocity=float(self.forward))

    def render(self, camera=None):
        f = np.zeros((48, 64, 3), dtype=np.uint8)
        f[..., 0] = int(255 * (self.t % 1.0))
        f[..., 2] = 120
        return f


class FakeCoupling:
    """
    Per leg, tibia ctrl = clip((flexor - extensor) / 450 Hz, -1, 1) on pools
    drawn from the fake VNC. `pools` holds index arrays and `step` takes
    pool-mean Hz, the shape body.coupling.Coupling.step takes.
    """

    def __init__(self, brain_n=64):
        self.pools = OrderedDict()
        base = brain_n // 2
        for i, leg in enumerate(LEG6):
            self.pools[f"{leg}/tibia/flexor"] = np.array([base + 4 * i, base + 4 * i + 1])
            self.pools[f"{leg}/tibia/extensor"] = np.array([base + 4 * i + 2, base + 4 * i + 3])
        self.n_reset = 0
        self.steps = 0

    def reset(self):
        self.n_reset += 1
        self.steps = 0

    def step(self, pool_hz, dt_s):
        self.steps += 1
        ctrl = OrderedDict()
        for leg in LEG6:
            f = float(pool_hz[f"{leg}/tibia/flexor"])
            e = float(pool_hz[f"{leg}/tibia/extensor"])
            ctrl[f"tibia_{leg}"] = float(np.clip((f - e) / 450.0, -1, 1))
        return ctrl


class _Pool:
    def __init__(self, idx):
        self.index_array = np.asarray(idx, dtype=np.int64)


class RealShapedCoupling(FakeCoupling):
    """
    The same arithmetic behind body.coupling.Coupling's surface: pools of
    objects with .index_array, record() as a method, pool_rates(run_out),
    and a filter_state property the runner records as ctrl_norm.
    """

    def __init__(self, brain_n=64):
        super().__init__(brain_n)
        self.pools = OrderedDict((k, _Pool(v)) for k, v in self.pools.items())
        self._u = {f"tibia_{leg}": 0.0 for leg in LEG6}

    def record(self):
        return {k: p.index_array for k, p in self.pools.items()}

    def pool_rates(self, run_out):
        return {k: float(np.mean(run_out[k])) for k in self.pools}

    @property
    def filter_state(self):
        return dict(self._u)

    def step(self, pool_hz, dt_s):
        ctrl = super().step(pool_hz, dt_s)
        for a, v in ctrl.items():
            self._u[a] += (1 - np.exp(-dt_s / 0.02)) * (v - self._u[a])
        return ctrl


class FakeProprio:
    """Drives every flexor pool at 450 Hz whenever the body reports contact on T1 left. No reset(), like the real one."""

    def __init__(self, coupling):
        self.flexors = tuple(int(i) for name, idx in coupling.pools.items() if name.endswith("flexor")
                             for i in getattr(idx, "index_array", idx))
        self.seen = []

    def drive(self, state):
        self.seen.append(float(state["body_height"]))
        return {self.flexors: 450.0} if state["contacts"]["T1L"] > 0 else {}


def trial(brain, body, cond, seed, seconds=0.5, **kw):
    return ol.run_trial(brain, body, FakeCoupling(brain.n), cond, seed, seconds=seconds, save=False, **kw)


# ---- timing ------------------------------------------------------------------------

class TestTiming(unittest.TestCase):
    def test_fifty_lif_steps_per_physics_step_with_state_carried(self):
        b = FakeBrain()
        trial(b, FakeBody(), "DRIVE", 0, seconds=0.5)
        self.assertEqual(len(b.calls), 50)                       # 0.5 s / 10 ms
        self.assertTrue(all(c["steps"] == 50 for c in b.calls))  # 10 ms / 0.2 ms
        self.assertIsNone(b.calls[0]["state"])
        self.assertEqual([c["state"] for c in b.calls[1:]], list(range(1, 50)))
        self.assertTrue(all(c["seed"] == 0 for c in b.calls))

    def test_state_reset_between_trials_on_one_brain(self):
        b = FakeBrain()
        trial(b, FakeBody(), "DRIVE", 0, seconds=0.2)
        trial(b, FakeBody(), "DRIVE", 1, seconds=0.2)
        self.assertEqual(len(b.calls), 40)
        self.assertIsNone(b.calls[20]["state"])
        self.assertEqual(b.calls[20]["seed"], 1)
        self.assertEqual(b.calls[39]["state"], 19)

    def test_lif_steps_read_from_the_brain_dt(self):
        self.assertEqual(ol.lif_steps_per_physics_step(FakeBrain(dt_ms=0.2)), 50)
        self.assertEqual(ol.lif_steps_per_physics_step(FakeBrain(dt_ms=0.5)), 20)
        with self.assertRaises(ValueError):
            ol.lif_steps_per_physics_step(FakeBrain(dt_ms=0.3))

    def test_drive_is_dna01_and_dna02_at_150_hz_and_nodrive_is_empty(self):
        b = FakeBrain()
        trial(b, FakeBody(), "DRIVE", 0, seconds=0.05)
        (key, hz), = b.last_drive.items()
        self.assertEqual(sorted(key), [3, 5, 7, 9])
        self.assertEqual(hz, 150.0)
        r = trial(b, FakeBody(), "NODRIVE", 0, seconds=0.05)
        self.assertEqual(b.last_drive, {})
        # NODRIVE is the passive-body control and is described as such in the record
        self.assertIn("passive-body control", r["meta"]["nodrive_note"])
        self.assertIn("no noise term", ol.CONSTANTS["nodrive"])
        self.assertIsNone(trial(b, FakeBody(), "DRIVE", 0, seconds=0.05)["meta"]["nodrive_note"])

    def test_open_coupling_needs_the_measured_signs_unless_told_otherwise(self):
        from body import coupling as cp
        from body import signs as sg
        if not cp.MOTOR_MAP_PATH.exists():
            self.skipTest("stage-0 motor map absent")
        body = FakeBody()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(sg.SignMapMissing):
                ol.open_coupling(body, signs_path=Path(d) / "none.json")
            p = Path(d) / "sign_map.json"
            p.write_text(json.dumps({"signs": {"tibia_T1_left": -1, "coxa_T9_left": 1}}), encoding="utf-8")
            c = ol.open_coupling(body, signs_path=p)
            self.assertEqual(c.signs, {"tibia_T1_left": -1.0})            # the actuator the fake lacks is dropped
            self.assertIn("1 signs for actuators this body lacks dropped", c.signs_source)
            self.assertEqual(c.policies["tibia_T1_left"].sign_source, "measured")
            self.assertEqual(c.policies["tibia_T1_right"].sign_source, "placeholder")
        c = ol.open_coupling(body, placeholder_signs=True)
        self.assertEqual(c.signs, {})
        self.assertIn("placeholder", c.signs_source)
        # the real coupling records real connectome indices, so the fake brain is sized to the connectome
        r = ol.run_trial(FakeBrain(n=165122), body, c, "DRIVE", 0, seconds=0.05, save=False)
        self.assertIn("placeholder", r["meta"]["coupling"]["signs_source"])
        self.assertEqual(r["meta"]["coupling"]["n_signs_measured"], 0)
        self.assertIn("tibia_T1_left", r["meta"]["coupling"]["signs_unmeasured_mapped"])

    def test_body_and_coupling_reset_per_trial_and_proprio_drive_reaches_the_body(self):
        b = FakeBrain()
        body = FakeBody()
        cp = FakeCoupling()
        pp = FakeProprio(cp)
        r = ol.run_trial(b, body, cp, "DRIVE+PROPRIO", 0, seconds=0.5, proprio=pp, save=False)
        self.assertEqual(body.n_reset, 2)      # constructor + trial
        self.assertEqual(cp.n_reset, 1)
        self.assertEqual(len(pp.seen), 50)
        self.assertEqual(r["condition"], "DRIVE+PROPRIO")
        # 450 Hz on the flexors saturates ctrl at +1 -> the tibia relaxes toward 1.5 rad
        self.assertGreater(body.q[body.names.index("tibia_T1_left")], 1.4)
        self.assertEqual(sorted(b.last_drive.keys(), key=len)[-1], pp.flexors)
        with self.assertRaises(ValueError):
            ol.run_trial(b, body, cp, "DRIVE+PROPRIO", 0, seconds=0.1, save=False)

    def test_condition_parsing(self):
        self.assertEqual(ol.parse_condition("DRIVE"), ("DRIVE", set()))
        self.assertEqual(ol.parse_condition("scrambled+proprio"), ("SCRAMBLED", {"PROPRIO"}))
        for bad in ("WALK", "DRIVE+VISION", ""):
            with self.assertRaises(ValueError):
                ol.parse_condition(bad)

    def test_real_shaped_coupling_record_method_pool_rates_and_filter_state(self):
        b = FakeBrain()
        cp = RealShapedCoupling()
        pp = FakeProprio(cp)
        pools = ol.coupling_pools(cp)
        self.assertEqual(list(pools), list(cp.pools))
        self.assertEqual(pools["T1_left/tibia/flexor"].tolist(), [32, 33])
        with tempfile.TemporaryDirectory() as d:
            r = ol.run_trial(b, FakeBody(), cp, "DRIVE+PROPRIO", 0, seconds=0.3, proprio=pp, build_dir=Path(d))
            rec = ol.load_trial(r["npz"])
        self.assertEqual(rec["ctrl_norm"].shape, (30, 6))
        self.assertEqual(rec["ctrl_norm_names"].tolist(), sorted(f"tibia_{leg}" for leg in LEG6))
        self.assertGreater(rec["ctrl_norm"][-1].min(), 0.9)          # the 20 ms filter has settled at +1
        self.assertEqual(rec["proprio_rates"].shape, (30, 1))
        self.assertEqual(rec["proprio_group_size"].tolist(), [12])
        self.assertEqual(float(rec["pool_rate_mean"][-1, 0]), 450.0)  # flexor pool mean through pool_rates()
        self.assertEqual(float(rec["contacts"][0, 0]), 1.0)          # "T1L" was read as T1_left

    def test_leg_key_normalises_every_spelling(self):
        for s in ("tibia_T1_left", "T1L", "T1_L", "T1_left", ("T1", "left"), ("T1", "L"), "touch_claw_T1_left"):
            self.assertEqual(ol.leg_key(s), "T1_left", s)
        self.assertEqual(ol.leg_key("coxa_abduct_T3_right"), "T3_right")
        self.assertIsNone(ol.leg_key("thorax"))
        self.assertEqual(ol.leg_of({"name": "x", "leg": "T2", "side": "R"}), "T2_right")
        self.assertEqual(ol.leg_of({"name": "femur_T2_left"}), "T2_left")


# ---- wiring ----------------------------------------------------------------------

class TestScrambledWiring(unittest.TestCase):
    def test_shuffle_preserves_degrees_and_touches_only_vnc_targets(self):
        b = FakeBrain()
        vnc = ol.vnc_mask(b.superclass)
        orig = b.indices.copy()
        with ol.wired(b, "SCRAMBLED", 0) as new:
            self.assertIs(new, b.indices)
            self.assertFalse(np.array_equal(new, orig))
            self.assertEqual(len(new), len(orig))
            self.assertTrue(np.array_equal(np.diff(b.indptr), np.diff(b.indptr)))        # out-degrees (indptr untouched)
            self.assertTrue(np.array_equal(vnc[new], vnc[orig]))                           # VNC-ness of each entry kept
            self.assertTrue(np.array_equal(new[~vnc[orig]], orig[~vnc[orig]]))             # non-VNC entries untouched
            self.assertTrue(np.array_equal(np.bincount(new[vnc[new]], minlength=b.n),
                                           np.bincount(orig[vnc[orig]], minlength=b.n)))    # VNC in-degrees kept
        self.assertTrue(np.array_equal(b.indices, orig))

    def test_shuffle_is_seeded(self):
        b = FakeBrain()
        vnc = ol.vnc_mask(b.superclass)
        a = ol.scramble_vnc_targets(b.indices, vnc, 0)
        self.assertTrue(np.array_equal(a, ol.scramble_vnc_targets(b.indices, vnc, 0)))
        self.assertFalse(np.array_equal(a, ol.scramble_vnc_targets(b.indices, vnc, 1)))

    def test_scrambled_trial_runs_on_shuffled_indices_and_restores_them(self):
        b = FakeBrain()
        orig = b.indices
        trial(b, FakeBody(), "SCRAMBLED", 2, seconds=0.1)
        self.assertTrue(all(c["indices"] is not orig for c in b.calls))
        self.assertIs(b.indices, orig)
        b.calls.clear()
        trial(b, FakeBody(), "DRIVE", 2, seconds=0.1)
        self.assertTrue(all(c["indices"] is orig for c in b.calls))

    def test_restored_even_when_the_trial_raises(self):
        b = FakeBrain()
        orig = b.indices

        class Broken(FakeBody):
            def step(self, dt):
                raise RuntimeError("physics exploded")
        with self.assertRaises(RuntimeError):
            trial(b, Broken(), "SCRAMBLED", 0, seconds=0.1)
        self.assertIs(b.indices, orig)


# ---- S1 ------------------------------------------------------------------------

class TestS1(unittest.TestCase):
    def test_standing_body_passes_for_the_whole_trial(self):
        r = trial(FakeBrain(), FakeBody(mode="stands"), "DRIVE", 0, seconds=1.0)
        s1 = r["metrics"]["S1"]
        self.assertTrue(s1["passed"])
        self.assertAlmostEqual(s1["time_standing_s"], 1.0)
        self.assertFalse(r["metrics"]["fell"])

    def test_sinking_body_fails_at_the_crossing_time(self):
        r = trial(FakeBrain(), FakeBody(mode="sinks"), "DRIVE", 0, seconds=1.0)
        s1 = r["metrics"]["S1"]
        self.assertFalse(s1["passed"])
        # 0.132 * exp(-t) < 0.7 * 0.132 at t = -ln 0.7 = 0.357 s
        self.assertGreater(s1["time_standing_s"], 0.30)
        self.assertLess(s1["time_standing_s"], 0.40)
        self.assertTrue(r["metrics"]["fell"])

    def test_s1_arithmetic(self):
        h = np.array([1.0, 0.9, 0.8, 0.69, 0.5])
        s = ol.s1_stands(h, 1.0, dt_s=0.01)
        self.assertFalse(s["passed"])
        self.assertAlmostEqual(s["time_standing_s"], 0.03)
        self.assertTrue(ol.s1_stands(h[:3], 1.0, dt_s=0.01)["passed"])


# ---- S2 ------------------------------------------------------------------------

class TestS2(unittest.TestCase):
    fs = 100.0

    def series(self, kind, seed=0, seconds=5.0):
        rng = np.random.default_rng(seed)
        t = np.arange(int(seconds * self.fs)) / self.fs
        if kind == "sine":
            return 0.3 * np.sin(2 * np.pi * 8.0 * t) + rng.normal(0, 0.03, len(t))
        if kind == "noise":
            return rng.normal(0, 0.1, len(t))
        if kind == "drift":  # a leg folding slowly, no rhythm
            return 1.2 * (1 - np.exp(-t / 1.5)) + rng.normal(0, 0.01, len(t))
        raise ValueError(kind)

    def test_eight_hz_cycle_passes_and_reports_its_frequency(self):
        r = ol.leg_cycles(self.series("sine"), self.fs, seed=0)
        self.assertTrue(r["passed"], r)
        self.assertGreater(r["peak_hz"], 7.0)
        self.assertLess(r["peak_hz"], 9.5)
        self.assertGreater(r["peak_height"], r["threshold"])

    def test_noise_and_drift_fail(self):
        for kind in ("noise", "drift"):
            for seed in range(3):
                r = ol.leg_cycles(self.series(kind, seed), self.fs, seed=seed)
                self.assertFalse(r["passed"], (kind, seed, r))

    def test_oscillations_outside_the_band_fail(self):
        t = np.arange(500) / self.fs
        rng = np.random.default_rng(0)
        slow = ol.leg_cycles(0.3 * np.sin(2 * np.pi * 3.0 * t) + rng.normal(0, 0.02, 500), self.fs)
        self.assertFalse(slow["passed"], slow)
        fast = ol.leg_cycles(0.3 * np.sin(2 * np.pi * 20.0 * t) + rng.normal(0, 0.02, 500), self.fs)
        self.assertFalse(fast["passed"], fast)
        self.assertEqual(fast["peak_lag"], 5)          # the 20 Hz fundamental, not the 10 Hz harmonic
        faster = ol.leg_cycles(0.3 * np.sin(2 * np.pi * 30.0 * t) + rng.normal(0, 0.02, 500), self.fs)
        self.assertFalse(faster["passed"], faster)      # period 3.33 samples: off the lag grid, still caught
        self.assertEqual(faster["peak_lag"], 3)

    def test_white_noise_false_positive_rate_is_near_nominal(self):
        # observed and surrogates are exchangeable under no rhythm, so ~5% pass; 50 seeds, deterministic
        passed = [ol.leg_cycles(np.random.default_rng(s).normal(0, 0.1, 500), self.fs, seed=s)["passed"]
                  for s in range(50)]
        self.assertLessEqual(sum(passed), 6, sum(passed))

    def test_flat_or_short_series_is_not_evaluable(self):
        self.assertFalse(ol.leg_cycles(np.zeros(500), self.fs)["evaluable"])
        self.assertFalse(ol.leg_cycles(np.ones(10), self.fs)["evaluable"])

    def test_four_of_six_legs_rule(self):
        legs = {leg: self.series("sine" if i < 4 else "noise", i) for i, leg in enumerate(LEG6)}
        r = ol.s2_legs_cycle(legs, self.fs, seed=0)
        self.assertTrue(r["passed"])
        self.assertEqual(r["legs_passing"], 4)
        legs = {leg: self.series("sine" if i < 3 else "noise", i) for i, leg in enumerate(LEG6)}
        self.assertFalse(ol.s2_legs_cycle(legs, self.fs, seed=0)["passed"])
        self.assertFalse(ol.s2_legs_cycle({}, self.fs)["passed"])

    def test_surrogates_are_seeded(self):
        x = self.series("sine")
        a, b = ol.leg_cycles(x, self.fs, seed=4), ol.leg_cycles(x, self.fs, seed=4)
        self.assertEqual(a["threshold"], b["threshold"])
        self.assertEqual(a["bare"]["threshold"], b["bare"]["threshold"])

    def test_bare_statistic_is_reported_next_to_the_implemented_one(self):
        # the written rule: band maximum of the raw autocorrelation vs the 95th percentile of surrogates
        r = ol.leg_cycles(self.series("sine"), self.fs, seed=0)
        b = r["bare"]
        self.assertTrue(b["evaluable"])
        self.assertTrue(b["passed"], b)
        self.assertGreater(b["band_max"], b["threshold"])
        self.assertAlmostEqual(b["peak_hz"], 8.0, delta=1.0)
        self.assertIn("mean-removed", b["statistic"])
        r = ol.leg_cycles(self.series("noise", 1), self.fs, seed=1)
        self.assertFalse(r["bare"]["passed"], r["bare"])
        # the two statistics can disagree, and that is the point of reporting both: a slow fold
        # passes the written rule (autocorrelation near 1 at every short lag) and fails the implemented one
        r = ol.leg_cycles(self.series("drift", 0), self.fs, seed=0)
        self.assertFalse(r["passed"])
        self.assertTrue(r["bare"]["passed"], r["bare"])
        self.assertFalse(ol.leg_cycles(np.zeros(500), self.fs)["bare"]["evaluable"])

    def test_bare_counts_per_trial(self):
        legs = {leg: self.series("sine" if i < 4 else "noise", i) for i, leg in enumerate(LEG6)}
        r = ol.s2_legs_cycle(legs, self.fs, seed=0)
        self.assertEqual(r["legs_passing_bare"], 4)
        self.assertTrue(r["passed_bare"])
        self.assertEqual(r["legs_bare"], list(LEG6[:4]))
        self.assertIn("bare", r["per_leg"]["T1_left"])
        r = ol.s2_legs_cycle({}, self.fs)
        self.assertEqual(r["legs_passing_bare"], 0)

    def test_deviations_from_the_written_s2_are_logged(self):
        c = ol.CONSTANTS
        self.assertIn("autocorrelation peak in 5-15 Hz above the 95th percentile", c["s2_preregistered"])
        whats = [d["what"] for d in c["deviations"]]
        self.assertEqual(whats, ["high-pass", "prominence", "fundamental"])
        for d in c["deviations"]:
            self.assertEqual(d["metric"], "S2")
            for k in ("preregistered", "implemented", "why", "when"):
                self.assertTrue(d[k], (d["what"], k))
        self.assertIn("never gating", c["s2_bare"])
        self.assertEqual(c["s4"], "SCRAMBLED fails S2 on every seed")

    def test_end_to_end_oscillating_body_passes_and_jittering_body_fails(self):
        r = trial(FakeBrain(), FakeBody(mode="oscillates", noise_sd=0.02), "DRIVE", 0, seconds=3.0)
        self.assertTrue(r["metrics"]["S2"]["passed"], r["metrics"]["S2"])
        self.assertEqual(r["metrics"]["S2"]["legs_passing"], 6)
        self.assertEqual(r["metrics"]["S2"]["joints"]["T2_right"], "tibia_T2_right")
        r = trial(FakeBrain(), FakeBody(mode="jitters", noise_sd=0.05), "DRIVE", 0, seconds=3.0)
        self.assertFalse(r["metrics"]["S2"]["passed"], r["metrics"]["S2"])

    def test_joint_choice_per_leg_falls_back_and_discloses(self):
        names = [f"tibia_{leg}" for leg in LEG6]
        self.assertEqual(list(ol.s2_joint_per_leg(names).values()), names)
        names = ["coxa_T1_left", "femur_T1_left", "tibia_T2_right"]
        j = ol.s2_joint_per_leg(names)
        self.assertEqual(j["T1_left"], "coxa_T1_left")
        self.assertEqual(j["T2_right"], "tibia_T2_right")
        self.assertIsNone(j["T3_left"])


# ---- S3, S4, PASS, P1 -----------------------------------------------------------

class TestS3S4(unittest.TestCase):
    def test_s3_is_the_integral_of_forward_velocity(self):
        r = trial(FakeBrain(), FakeBody(forward_cm_s=0.5), "DRIVE", 0, seconds=5.0)
        self.assertAlmostEqual(r["metrics"]["S3"]["forward_cm"], 2.5, places=6)
        self.assertAlmostEqual(r["metrics"]["S3"]["xy_displacement_cm"], 2.5, places=6)
        s = ol.s3_progress([1.0, 1.0, -1.0, 0.5], dt_s=0.01, xy=[[0, 0], [0.01, 0], [0.02, 0], [0.01, 0], [0.015, 0]])
        self.assertAlmostEqual(s["forward_cm"], 0.015)
        self.assertAlmostEqual(s["xy_displacement_cm"], 0.015)
        self.assertAlmostEqual(s["xy_path_length_cm"], 0.035)

    def test_s4_rule_is_scrambled_fails_s2_on_every_seed(self):
        # the preregistration: "SCRAMBLED fails S2"; one passing seed is a failed control
        self.assertEqual(ol.S4_MAX_SCRAMBLED_PASSING, 0)
        self.assertTrue(ol.s4_control([False] * 4)["passed"])
        self.assertFalse(ol.s4_control([True, False, False, False])["passed"])
        self.assertFalse(ol.s4_control([True, True, False, False])["passed"])
        self.assertFalse(ol.s4_control([])["passed"])
        self.assertEqual(ol.CONSTANTS["s4_max_scrambled_passing"], 0)

    def test_stage_pass_rule(self):
        ok = ol.s4_control([False] * 4)
        bad = ol.s4_control([True] * 4)
        self.assertTrue(ol.stage_pass([True, True, True, False], ok)["passed"])
        self.assertFalse(ol.stage_pass([True, True, False, False], ok)["passed"])
        self.assertFalse(ol.stage_pass([True] * 4, bad)["passed"])

    def test_p1_rule(self):
        self.assertTrue(ol.p1_proprioception([5, 5, 4.9, 5], [0.4, 0.3, 0.5, 0.4])["passed"])
        self.assertFalse(ol.p1_proprioception([1, 2, 3, 4], [1, 2, 3, 4])["passed"])
        self.assertFalse(ol.p1_proprioception([1, 5, 1, 5], [2, 2, 3, 3])["passed"])   # 3 vs 2.5, SE too wide
        self.assertFalse(ol.p1_proprioception([5], [1])["passed"])                     # no SE from one seed


# ---- summary and recording -------------------------------------------------------

class TestSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.brain = FakeBrain()
        cls.results = []
        for seed in range(4):
            cls.results.append(trial(cls.brain, FakeBody(mode="oscillates", noise_sd=0.02, seed=seed), "DRIVE", seed, seconds=2.0))
            cls.results.append(trial(cls.brain, FakeBody(mode="jitters", noise_sd=0.05, seed=seed), "SCRAMBLED", seed, seconds=2.0))
            cls.results.append(trial(cls.brain, FakeBody(mode="sinks", seed=seed), "NODRIVE", seed, seconds=2.0))

    def test_pass_when_drive_cycles_and_scrambled_does_not(self):
        s = ol.summarise(self.results)
        self.assertTrue(s["PASS"], s["verdicts"])
        self.assertEqual(s["verdicts"]["S2"]["drive_seeds_passing"], 4)
        self.assertEqual(s["verdicts"]["S4"]["scrambled_seeds_passing"], 0)
        # the written rule's statistic travels with the verdict, reported and not gating
        self.assertEqual(s["verdicts"]["S2_bare"]["drive_seeds_passing"], 4)
        self.assertFalse(s["verdicts"]["S2_bare"]["gating"])
        self.assertEqual(s["conditions"]["DRIVE"]["S2_legs_passing_bare"], [6, 6, 6, 6])
        self.assertEqual(s["constants"]["deviations"], ol.DEVIATIONS)
        self.assertIn("passive-body control", s["constants"]["nodrive"])

    def test_one_scrambled_seed_cycling_fails_the_control(self):
        # the preregistration's S4 read strictly: with one SCRAMBLED seed passing S2 the stage does not PASS
        results = [r for r in self.results if not (r["condition"] == "SCRAMBLED" and r["seed"] == 0)]
        results.append(trial(self.brain, FakeBody(mode="oscillates", noise_sd=0.02, seed=0), "SCRAMBLED", 0, seconds=2.0))
        s = ol.summarise(results)
        self.assertEqual(s["verdicts"]["S4"]["scrambled_seeds_passing"], 1)
        self.assertFalse(s["verdicts"]["S4"]["passed"])
        self.assertFalse(s["PASS"])
        self.assertEqual(s["conditions"]["NODRIVE"]["S1_seeds_passing"], 0)
        self.assertEqual(s["conditions"]["DRIVE"]["S1_seeds_passing"], 4)
        self.assertEqual(s["n_trials"], 12)

    def test_fail_when_drive_does_not_cycle(self):
        swapped = [r for r in self.results if r["condition"] != "DRIVE"]
        for seed in range(4):
            swapped.append(trial(self.brain, FakeBody(mode="jitters", noise_sd=0.05, seed=seed), "DRIVE", seed, seconds=2.0))
        s = ol.summarise(swapped)
        self.assertFalse(s["PASS"])
        self.assertTrue(s["verdicts"]["S4"]["passed"])

    def test_summary_is_deterministic_and_json_serialisable(self):
        a = json.dumps(ol.summarise(self.results))
        b = json.dumps(ol.summarise(list(reversed(self.results))))
        self.assertEqual(a, b)
        again = trial(self.brain, FakeBody(mode="oscillates", noise_sd=0.02, seed=1), "DRIVE", 1, seconds=2.0)
        same = [r for r in self.results if r["condition"] == "DRIVE" and r["seed"] == 1][0]
        self.assertEqual(json.dumps(again["metrics"]), json.dumps(same["metrics"]))

    def test_not_evaluable_without_both_conditions(self):
        s = ol.summarise([r for r in self.results if r["condition"] == "DRIVE"])
        self.assertFalse(s["PASS"])
        self.assertFalse(s["verdicts"]["evaluable"])

    def test_p1_appears_with_proprio_condition(self):
        pro = [dict(r, condition="DRIVE+PROPRIO") for r in self.results if r["condition"] == "DRIVE"]
        base = [dict(r, condition="DRIVE") for r in self.results if r["condition"] == "NODRIVE"]
        s = ol.summarise(pro + base)
        self.assertIn("P1", s["verdicts"])
        self.assertTrue(s["verdicts"]["P1"]["passed"])


class TestRecording(unittest.TestCase):
    def test_npz_written_and_metrics_recomputable_from_it(self):
        with tempfile.TemporaryDirectory() as d:
            b = FakeBrain()
            r = ol.run_trial(b, FakeBody(mode="oscillates", forward_cm_s=0.2), FakeCoupling(), "DRIVE", 3,
                             seconds=1.0, build_dir=Path(d), save=True)
            p = Path(r["npz"])
            self.assertEqual(p.name, "openloop_DRIVE_3.npz")
            rec = ol.load_trial(p)
            for k in ("time", "joint_angles", "joint_velocities", "contacts", "body_height", "body_pitch", "body_roll",
                      "xy_position", "forward_velocity", "pool_rate_mean", "mn_rates", "ctrl", "brain_total_hz",
                      "joint_names", "pool_names", "ctrl_names", "mn_index", "initial_joint_angles"):
                self.assertIn(k, rec, k)
            self.assertEqual(rec["joint_angles"].shape, (100, 12))
            self.assertEqual(rec["pool_rate_mean"].shape, (100, 12))
            self.assertEqual(rec["mn_rates"].shape, (100, 24))
            self.assertEqual(rec["ctrl"].shape, (100, 6))
            self.assertEqual(rec["meta"]["lif_steps_per_physics_step"], 50)
            self.assertEqual(rec["meta"]["condition"], "DRIVE")
            self.assertEqual(json.dumps(ol.trial_metrics(rec)), json.dumps(r["metrics"]))


# ---- renderer --------------------------------------------------------------------

class TestRenderer(unittest.TestCase):
    def frames(self, n=20):
        out = []
        for i in range(n):
            f = np.zeros((48, 64, 3), dtype=np.uint8)
            f[..., 1] = int(255 * i / n)
            out.append(f)
        return out

    def test_twenty_frames_make_a_file(self):
        with tempfile.TemporaryDirectory() as d:
            info = rd.write_video(self.frames(), Path(d) / "clip", fps=20)
            p = Path(info["path"])
            self.assertTrue(p.exists(), info)
            self.assertEqual(info["n_frames"], 20)
            self.assertIn(info["format"], ("mp4", "gif", "png"))
            if rd.mp4_available():
                self.assertEqual(info["format"], "mp4", info)
                self.assertEqual(p.suffix, ".mp4")
                self.assertGreater(p.stat().st_size, 0)

    def test_panel_draws_and_advances(self):
        panel = rd.LegPanel(seconds=5.0, width=320, height=480)
        t = np.arange(200) / 100.0
        ang = np.column_stack([0.3 * np.sin(2 * np.pi * 8 * t + i) for i in range(6)])
        a = panel.draw(0.0, t[:1], ang[:1])
        b = panel.draw(2.0, t, ang)
        self.assertEqual(a.shape, (480, 320, 3))
        self.assertEqual(a.dtype, np.uint8)
        self.assertFalse(np.array_equal(a, b))
        # the panel is scaled to the body frame's height (480 -> 48 here; a no-op at 640x480)
        self.assertEqual(rd.compose(self.frames(1)[0], a).shape, (48, 64 + 320, 3))

    def test_trial_with_video_writes_it(self):
        with tempfile.TemporaryDirectory() as d:
            r = ol.run_trial(FakeBrain(), FakeBody(mode="oscillates"), FakeCoupling(), "NODRIVE", 0, seconds=0.5,
                             build_dir=Path(d), save=False, video=True)
            self.assertTrue(Path(r["video"]).exists(), r)
            self.assertEqual(r["video_frames"], 25)   # every 2nd of 50 steps
            self.assertIn(r["video_format"], ("mp4", "gif", "png"))


if __name__ == "__main__":
    unittest.main()
