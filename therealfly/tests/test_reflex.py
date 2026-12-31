"""
Reflex runner checks on fakes: no brain is loaded, no MuJoCo model is built. The
FakeBrain carries a toy reflex (a leg's flexor pool follows its claw drive above the
standing rate, its extensor pool below it) only while its wiring is the original, so the
whole pipeline (schedule -> poser -> encoding -> drive -> brain -> record -> summary ->
R0-R4 -> verdict) is exercised end to end, and its noise is drawn from a generator
carried in the state so determinism is a real check. The metric tests feed the pure
functions hand-made summaries built to pass and to fail each rule. The sensory side is
the real body.proprioception.Proprioception on fake groups, so R0's numbers are the
committed encoding's. Run: py -m pytest -q tests/test_reflex.py
"""
import hashlib
import json
import re
import tempfile
import types
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np

from body import reflex as rf
from body.proprioception import Group, Proprioception

LEG6 = rf.LEG6
A = rf.AMPLITUDE_RAD


# ---- fakes --------------------------------------------------------------------------------------------

def fake_groups(base=2200):
    """30 groups (claw / club / hook / hair plate / campaniform per leg), 3 cells each, inside the fake VNC (indices >= 2000)."""
    groups = []
    i = base
    for leg6 in LEG6:
        L, S = rf.leg_parts(leg6)
        for organ, sub, mod, role in (("chordotonal", "claw", "position", "femur-tibia"),
                                      ("chordotonal", "club", "velocity", "femur-tibia"),
                                      ("chordotonal", "hook", "velocity", "femur-tibia"),
                                      ("hair_plate", None, "position", "thorax-coxa"),
                                      ("campaniform", None, "contact", "leg tip")):
            key = f"{leg6}/{organ}" + (f"_{sub}" if sub else "") + f"/{mod}"
            groups.append(Group(key=key, leg=L, side=S, organ=organ, subpop=sub, modality=mod, role=role, direction=0,
                                confidence="high", indices=np.array([i, i + 1, i + 2], dtype=np.int64)))
            i += 3
    return groups


def fake_joints():
    return [OrderedDict(name=f"{kind}_{leg6}", range=[-1.35, 1.3] if kind == "tibia" else [-0.6, 0.9])
            for leg6 in LEG6 for kind in ("tibia", "coxa")]


def fake_proprio():
    joints = fake_joints()
    return Proprioception(fake_groups(), joints, {j["name"]: j["range"] for j in joints})


def fake_motor_doc(base=2400):
    """A stage-0-shaped motor map: per leg 3 flexors, 2 extensors, 2 coxa cells; indices from `base`."""
    rows = []
    i = base
    for leg6 in LEG6:
        L, S = rf.leg_parts(leg6)
        side = "L" if S == "left" else "R"
        for grp, n in (("flexor", 3), ("extensor", 2)):
            for _ in range(n):
                rows.append(OrderedDict(index=i, **{"class": "leg"}, leg=L, side=side, joint="femur-tibia",
                                        muscle="tibia flexor" if grp == "flexor" else "tibia extensor",
                                        muscle_group=grp, confidence="high"))
                i += 1
        for _ in range(2):
            rows.append(OrderedDict(index=i, **{"class": "leg"}, leg=L, side=side, joint="coxa-trochanter",
                                    muscle="trochanter flexor", muscle_group="flexor", confidence="high"))
            i += 1
    rows.append(OrderedDict(index=i, **{"class": "wing"}, leg=None, side="L", joint=None, muscle=None, muscle_group="unknown", confidence="none"))
    return {"motor_neurons": rows}


class FakePoser:
    """Twelve joints (tibia and coxa per leg), the posed joint set, a touch force that follows the knee (the confound)."""

    def __init__(self, touch_slope=0.3, weight=0.966, other_drift=0.0):
        self.names = [j["name"] for j in fake_joints()]
        self.calls = []
        self.n_reset = 0
        self.slope = touch_slope
        self.w = weight
        self.other_drift = other_drift      # the other claws' touch shifting with the posed knee (the solver does this)

    def reset(self):
        self.n_reset += 1

    def pose(self, joint, q, qd):
        self.calls.append((joint, float(q), float(qd)))
        angles = OrderedDict((n, 0.0) for n in self.names)
        vels = OrderedDict((n, 0.0) for n in self.names)
        contacts = OrderedDict((rf.short_leg(leg6), self.w / 6.0 + self.other_drift * float(q)) for leg6 in LEG6)
        if joint is not None:
            angles[joint] = float(q)
            vels[joint] = float(qd)
            leg6 = joint.split("_", 1)[1]
            contacts[rf.short_leg(leg6)] = self.w / 6.0 + self.slope * float(q)
        return OrderedDict(joint_angles=angles, joint_velocities=vels, contacts=contacts, body_height=0.132,
                           body_pitch=0.0, body_roll=0.0)


class FakeBrain:
    """
    Rates echo the drive with a little seeded noise; a toy resistance reflex on the
    original wiring only: each leg's flexor pool fires at gain x (claw drive - 111.7)
    above zero, its extensor pool at gain/2 x (111.7 - claw drive) above zero. State
    carries a call counter and the noise generator's state, as flysim carries its rng.
    """

    def __init__(self, n=4000, dt_ms=0.2, seed=0, gain=0.3, noise=0.3, reflex=None, batch=True):
        self.n = n
        self.p = types.SimpleNamespace(dt=dt_ms)
        self.types = np.array(["cell"] * n, dtype="<U8")
        self.superclass = np.array(["cb_intrinsic"] * (n // 2) + ["vnc_intrinsic"] * (n // 2), dtype="<U16")
        rng = np.random.default_rng(seed)
        counts = rng.integers(0, 8, size=n)
        self.indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.indices = rng.integers(0, n, size=int(counts.sum())).astype(np.int32)
        self._original = self.indices
        self.wdata = rng.random(len(self.indices)).astype(np.float32)
        self.gain, self.noise = gain, noise
        self.reflex = reflex or {}       # leg6 -> (claw indices, flexor indices, extensor indices)
        self.calls = []
        self.batch_sizes = []
        self.rebuilds = 0
        self.last_drives = []
        if not batch:
            self.run_batch = None

    def _build_operator(self):
        self.rebuilds += 1

    @property
    def original_wiring(self):
        return self.indices is self._original or np.array_equal(self.indices, self._original)

    def run(self, drive, steps, gains=None, record=None, seed=0, spike_log=False, state=None):
        self.calls.append(OrderedDict(steps=int(steps), state=None if state is None else int(state["calls"]),
                                      seed=int(seed), original=self.original_wiring))
        self.last_drive = dict(drive)
        rng = np.random.default_rng(seed) if state is None else np.random.default_rng()
        if state is not None:
            rng.bit_generator.state = state["rng"]
        rate = np.zeros(self.n)
        for k, r in drive.items():
            rate[np.asarray(k, dtype=np.int64)] = float(r)
        if self.original_wiring:
            for leg6, (claw, fl, ex) in self.reflex.items():
                c = float(rate[np.asarray(claw)].mean())
                rate[np.asarray(fl)] = max(0.0, self.gain * (c - 111.7))
                rate[np.asarray(ex)] = max(0.0, 0.5 * self.gain * (111.7 - c))
        rate = np.maximum(0.0, rate + self.noise * rng.normal(size=self.n) * (rate > 0))
        out = {name: rate[np.asarray(idx, dtype=np.int64)] for name, idx in (record or {}).items()}
        out["_total_hz"] = float(rate.mean())
        out["_spikes_per_sec"] = float(rate.sum())
        out["_fired"] = np.flatnonzero(rate)
        out["_state"] = {"calls": (0 if state is None else int(state["calls"])) + 1, "rng": rng.bit_generator.state,
                         "v": np.zeros(self.n, np.float32), "refr": np.zeros(self.n, np.int32)}
        return out

    def run_batch(self, drives, steps, gains=None, record=None, seeds=None, spike_log=False, states=None, random_sources=None):
        self.batch_sizes.append(len(drives))
        self.last_drives = [dict(d) for d in drives]
        states = states or [None] * len(drives)
        return [self.run(d, steps, record=record, seed=s, state=st) for d, s, st in zip(drives, seeds, states)]


def fake_setup(reflex=True, batch=True, gain=0.3, noise=0.3):
    proprio = fake_proprio()
    pools = rf.Pools(fake_motor_doc())
    gm = rf.groups_of(proprio)
    wiring = {}
    if reflex:
        for leg6 in LEG6:
            wiring[leg6] = (gm[rf.feco_keys(leg6)[0]].indices, pools.knee[(leg6, "flexor")], pools.knee[(leg6, "extensor")])
    brain = FakeBrain(reflex=wiring, batch=batch, gain=gain, noise=noise)
    # MANC-style type codes on the fake claw / hook / club cells, for R5's split
    for leg6 in LEG6:
        claw, club, hook = (gm[k].indices for k in rf.feco_keys(leg6))
        brain.types[claw[0]], brain.types[claw[1]], brain.types[claw[2]] = "SNpp50", "SNpp51", "SNpp51"
        brain.types[hook[0]], brain.types[hook[1]], brain.types[hook[2]] = "SNpp39", "SNpp41", "SNpp41"
        brain.types[club] = "SNpp40"
    vnc = np.flatnonzero(rf.vnc_mask(brain.superclass)).astype(np.int64)
    return brain, FakePoser(), proprio, pools, vnc


def synth_summaries(resp, scr_resp=None, contra_frac=0.1, seeds=range(6), legs=rf.LEGS_TESTED, noise=0.2,
                    vnc_hold_frac=0.002, vnc_rest_frac=0.001, rate_rest=0.01, rate_hold=0.02, label="",
                    override=None):
    """
    Hand-made trial summaries in trial_summary's shape. `resp[(leg, dir)] = (dF, dE)` is
    the HOLD - REST change of the perturbed leg's pools in REAL trials (the contralateral
    leg gets contra_frac of it); scr_resp the same for SCRAMBLED; silent trials have none.
    `override(summary)` may edit one summary in place (to break a rule).
    """
    rng = np.random.default_rng(7)

    def pools(dF, dE):
        d = OrderedDict()
        for leg6 in LEG6:
            n = rng.normal(0.0, noise, 8)
            F0, E0 = 5.0 + n[0], 2.0 + n[1]
            d[leg6] = OrderedDict(F_rest=F0, E_rest=E0, F_ramp=F0 + n[2], E_ramp=E0 + n[3],
                                  F_hold=F0 + dF.get(leg6, 0.0) + n[4], E_hold=E0 + dE.get(leg6, 0.0) + n[5],
                                  F_post=F0 + n[6], E_post=E0 + n[7])
        return d

    def vnc():
        return OrderedDict(n=22743, rate_rest=rate_rest, rate_ramp=rate_rest, rate_hold=rate_hold, rate_post=rate_rest,
                           active_frac_max_rest=vnc_rest_frac, active_frac_max_hold=vnc_hold_frac, active_max_hold=40, rate_max_step=rate_hold)

    out = []
    for cond, table in (("REAL", resp), ("SCRAMBLED", scr_resp if scr_resp is not None else {})):
        silent = "SILENT" if cond == "REAL" else "SILENT-SCRAMBLED"
        for seed in seeds:
            for leg in legs:
                for d in rf.DIRECTIONS:
                    dF, dE = table.get((leg, d), (0.0, 0.0))
                    s = OrderedDict(arm="STANDING", condition=cond, leg=leg, direction=d, seed=int(seed), label=label,
                                    pools=pools({leg: dF, rf.contra(leg): contra_frac * dF}, {leg: dE, rf.contra(leg): contra_frac * dE}),
                                    vnc=vnc(), leg_mn_active=20, drive_cells_mean=100.0, latency_ms=20.0,
                                    touch=OrderedDict(rest=0.16, hold=0.2, change=0.04), joints=OrderedDict())
                    out.append(s)
            out.append(OrderedDict(arm="STANDING", condition=silent, leg=None, direction=None, seed=int(seed), label=label,
                                   pools=pools({}, {}), vnc=vnc(), leg_mn_active=20, drive_cells_mean=100.0))
    if override is not None:
        for s in out:
            override(s)
    return out


PASSING = {(leg, "EXT"): (10.0, -1.0) for leg in rf.LEGS_TESTED}
PASSING.update({(leg, "FLEX"): (-1.0, 4.0) for leg in rf.LEGS_TESTED})


# ---- the schedule -------------------------------------------------------------------------------------

class TestSchedule(unittest.TestCase):
    def test_protocol_timeline_in_steps(self):
        s = rf.DEFAULT_SCHEDULE
        self.assertEqual(s.n_steps, 110)
        self.assertAlmostEqual(s.trial_s, 1.1)
        self.assertEqual(s.marks, (30, 40, 70, 80))
        self.assertEqual(dict(s.windows()), {"REST": (10, 30), "RAMP": (30, 40), "HOLD": (45, 70), "POST": (90, 110)})
        self.assertAlmostEqual(s.amplitude_rad, 0.314159, places=6)
        self.assertAlmostEqual(s.velocity_rad_s, 3.14159, places=5)
        self.assertEqual([s.phase(k) for k in (0, 29, 30, 39, 40, 69, 70, 79, 80, 109)],
                         ["rest", "rest", "ramp", "ramp", "hold", "hold", "return", "return", "rest", "rest"])

    def test_ramp_hold_return_values(self):
        q, qd = rf.DEFAULT_SCHEDULE.trajectory("EXT")
        self.assertEqual(len(q), 110)
        self.assertEqual(q[0], 0.0)
        self.assertEqual(q[29], 0.0)
        self.assertEqual(q[30], 0.0)
        self.assertAlmostEqual(q[35], A / 2)
        self.assertAlmostEqual(q[40], A)
        self.assertAlmostEqual(q[69], A)
        self.assertAlmostEqual(q[70], A)
        self.assertAlmostEqual(q[75], A / 2)
        self.assertEqual(q[80], 0.0)
        self.assertEqual(q[109], 0.0)
        v = A / 0.1
        self.assertTrue(np.all(qd[30:40] == v))
        self.assertTrue(np.all(qd[70:80] == -v))
        self.assertTrue(np.all(qd[:30] == 0) and np.all(qd[40:70] == 0) and np.all(qd[80:] == 0))
        qf, qdf = rf.DEFAULT_SCHEDULE.trajectory("FLEX")
        self.assertTrue(np.array_equal(qf, -q) and np.array_equal(qdf, -qd))
        q0, qd0 = rf.DEFAULT_SCHEDULE.trajectory(None)
        self.assertTrue(not q0.any() and not qd0.any())

    def test_custom_schedule_and_json_roundtrip(self):
        s = rf.Schedule(rest_before_s=0.1, ramp_s=0.1, hold_s=0.2, return_s=0.0, rest_after_s=0.0,
                        windows_s=(("REST", (0.05, 0.1)), ("RAMP", (0.1, 0.2)), ("HOLD", (0.25, 0.4)), ("POST", (0.35, 0.4))))
        self.assertEqual(s.n_steps, 40)
        self.assertEqual(s.marks, (10, 20, 40, 40))
        self.assertEqual(rf.Schedule.from_json(json.loads(json.dumps(s.to_json()))), s)
        with self.assertRaises(ValueError):
            rf.Schedule(windows_s=(("HOLD", (0.9, 1.2)),)).windows()
        with self.assertRaises(ValueError):
            rf.Schedule(ramp_s=0.105).marks

    def test_pulse_schedule(self):
        p = rf.DEFAULT_PULSE
        self.assertEqual(p.n_steps, 80)
        self.assertEqual(p.pulse_steps, (30, 35))
        self.assertEqual([p.pulse_on(k) for k in (29, 30, 34, 35)], [False, True, True, False])
        self.assertEqual(dict(p.windows()), {"PRE": (20, 30), "PULSE": (30, 35), "C0": (30, 45), "C1": (35, 65)})
        self.assertEqual(rf.CALIBRATION_PULSE.n_steps, 35)


# ---- the encoding (R0 with no brain) and the pools --------------------------------------------------------

class TestApparatus(unittest.TestCase):
    def test_expected_rates_equal_the_protocols_numbers(self):
        e = rf.expected_rates()
        for k, v in rf.R0_PROTOCOL_HZ.items():
            self.assertAlmostEqual(e[k], v, delta=rf.R0_TOL_HZ, msg=k)
        self.assertEqual(e["knee_range"], [-1.35, 1.3])

    def test_pools_from_a_synthetic_map(self):
        p = rf.Pools(fake_motor_doc())
        self.assertEqual(len(p.leg), 42)
        self.assertEqual(len(p.knee[("T1_left", "flexor")]), 3)
        self.assertEqual(len(p.knee[("T3_right", "extensor")]), 2)
        self.assertEqual(list(p.joints["T2_left"]), ["coxa-trochanter", "femur-tibia"])
        rates = np.zeros((4, 42))
        rates[:, p.positions(p.knee[("T1_left", "flexor")])] = [[1, 2, 3]] * 4
        self.assertTrue(np.allclose(p.pool_rate(rates, "T1_left", "flexor"), 2.0))
        self.assertTrue(np.all(p.pool_rate(rates, "T1_right", "flexor") == 0))

    def test_section_6_index_table_against_the_motor_map(self):
        if not (rf.MOTOR_MAP.exists() and rf.PROTOCOL.exists()):
            raise unittest.SkipTest("build/motor_map.json or the protocol is absent")
        text = rf.PROTOCOL.read_text(encoding="utf-8")
        rows = re.findall(r"^\| (T[123][LR]) (flexor|extensor) \| (\d+) \| ([0-9, ]+) \|$", text, re.M)
        self.assertEqual(len(rows), 12)
        p = rf.Pools.load()
        for short, grp, n, idx in rows:
            leg6 = next(l for l in LEG6 if rf.short_leg(l) == short)
            listed = [int(x) for x in idx.split(",")]
            self.assertEqual(int(n), len(listed))
            self.assertEqual(listed, [int(i) for i in p.knee[(leg6, grp)]], f"{short} {grp}")
        self.assertEqual(len(p.leg), 381)

    def test_names(self):
        self.assertEqual(rf.contra("T2_left"), "T2_right")
        self.assertEqual(rf.short_leg("T3_right"), "T3R")
        self.assertEqual(rf.knee_joint("T1_left"), "tibia_T1_left")
        self.assertEqual(rf.feco_keys("T1_left")[0], "T1_left/chordotonal_claw/position")
        with self.assertRaises(ValueError):
            rf.leg_parts("T4_left")


# ---- the runner on fakes ------------------------------------------------------------------------------------

class TestRunner(unittest.TestCase):
    def one(self, arm="STANDING", leg="T1_left", direction="EXT", cond="REAL", **kw):
        brain, poser, proprio, pools, vnc = fake_setup(**kw)
        case = rf.Case(cond, leg, direction, rf.selection(proprio, arm, leg))
        recs = rf.run_open_batch(brain, poser, proprio, pools, vnc, [case], seed=0, arm=arm)
        return brain, poser, proprio, pools, recs[0]

    def test_perturbed_joint_follows_the_ramp_exactly(self):
        brain, poser, proprio, pools, rec = self.one()
        q, qd = rf.DEFAULT_SCHEDULE.trajectory("EXT")
        self.assertEqual(len(poser.calls), 110)
        self.assertTrue(all(j == "tibia_T1_left" for j, _, _ in poser.calls))
        self.assertTrue(np.array_equal(np.array([c[1] for c in poser.calls]), q))
        self.assertTrue(np.array_equal(np.array([c[2] for c in poser.calls]), qd))
        self.assertTrue(np.array_equal(rec["q"], q))

    def test_fifty_lif_steps_per_step_with_state_carried_per_column(self):
        brain, poser, proprio, pools, vnc = fake_setup()
        cases = rf.open_cases("STANDING", proprio, legs=("T1_left",))
        self.assertEqual([c.name for c in cases], ["REAL/T1_left/EXT", "REAL/T1_left/FLEX", "SILENT/-/-"])
        rf.run_open_batch(brain, poser, proprio, pools, vnc, cases, seed=3)
        B = 3
        self.assertEqual(len(brain.calls), 110 * B)
        self.assertEqual(brain.batch_sizes, [B] * 110)
        self.assertTrue(all(c["steps"] == 50 and c["seed"] == 3 for c in brain.calls))
        for k in range(110):
            for b in range(B):
                self.assertEqual(brain.calls[k * B + b]["state"], None if k == 0 else k)

    def test_standing_drives_every_group_and_local_only_the_legs_feco(self):
        brain, poser, proprio, pools, rec = self.one("STANDING")
        self.assertEqual(len(brain.last_drive), 30)
        self.assertEqual(rec["driven_cells"], 90)
        brain, poser, proprio, pools, rec = self.one("LOCAL", leg="T2_left")
        gm = rf.groups_of(proprio)
        want = {tuple(int(i) for i in gm[k].indices) for k in rf.feco_keys("T2_left")}
        self.assertEqual(set(brain.last_drive), want)
        self.assertEqual(rec["driven_groups"], rf.feco_keys("T2_left"))
        # the silent case of LOCAL drives the named leg at its standing rates; STANDING's silent drives all 30
        cases = rf.open_cases("LOCAL", proprio, legs=("T2_left", "T3_left"))
        self.assertEqual([c.name for c in cases[-2:]], ["SILENT/T2_left/-", "SILENT/T3_left/-"])
        self.assertEqual(len(cases), 6)
        with self.assertRaises(ValueError):
            rf.selection(proprio, "LOCAL")

    def test_r0_the_encoding_sees_the_protocols_numbers(self):
        brain, poser, proprio, pools, rec = self.one("STANDING", direction="EXT")
        s = rf.trial_summary(rec, pools)
        r0 = s["R0"]
        self.assertAlmostEqual(r0["claw_rest"], 111.70, delta=0.01)
        self.assertAlmostEqual(r0["claw_hold"], 133.04, delta=0.01)
        self.assertTrue(all(abs(x - 31.42) <= 0.01 for x in r0["clubhook_ramp"]))
        self.assertEqual(r0["clubhook_hold"], [0.0, 0.0])
        self.assertEqual(r0["others_varying"], [])
        self.assertTrue(r0["passed"], r0)
        self.assertGreater(s["touch"]["change"], 0.0)          # the confound is recorded
        self.assertNotEqual(r0["campaniform_rest_hold"][0], r0["campaniform_rest_hold"][1])
        brain, poser, proprio, pools, rec = self.one("STANDING", direction="FLEX")
        self.assertAlmostEqual(rf.trial_summary(rec, pools)["R0"]["claw_hold"], 90.36, delta=0.01)
        brain, poser, proprio, pools, rec = self.one("LOCAL")
        self.assertTrue(rf.trial_summary(rec, pools)["R0"]["others_undriven"])

    def test_r0_fails_when_another_group_moves(self):
        brain, poser, proprio, pools, rec = self.one()
        keys = rec["group_keys"]
        j = keys.index("T1_right/chordotonal_claw/position")
        rec["proprio_rates"][50, j] += 1.0
        r0 = rf.trial_summary(rec, pools)["R0"]
        self.assertFalse(r0["passed"])
        self.assertFalse(r0["passed_excluding_contact"])
        self.assertIn("T1_right/chordotonal_claw/position", r0["others_varying"])

    def test_r0_both_readings_when_the_other_claws_touch_drifts(self):
        # what the real apparatus does (2026-09-13 smoke): posing one knee moves the other claws' touch by ~0.1 %
        brain, poser, proprio, pools, vnc = fake_setup()
        poser.other_drift = 0.001
        case = rf.Case("REAL", "T1_left", "EXT", rf.selection(proprio, "STANDING"))
        rec = rf.run_open_batch(brain, poser, proprio, pools, vnc, [case], seed=0)[0]
        s = rf.trial_summary(rec, pools)
        r0 = s["R0"]
        self.assertFalse(r0["passed"])                                   # the strict reading
        self.assertTrue(r0["passed_excluding_contact"])                  # the other reading
        self.assertTrue(all(k.endswith("/campaniform/contact") for k in r0["others_varying"]))
        self.assertEqual(r0["others_varying_excluding_contact"], [])
        self.assertLess(r0["others_max_span_hz"], 0.1)
        ev = rf.evaluate_arm([s])
        self.assertTrue(ev["void_under_strict_R0"])
        self.assertFalse(ev["void_under_R0_excluding_contact"])
        self.assertEqual(len(rf.DEVIATIONS), 3)

    def test_toy_reflex_is_read_with_the_right_sign(self):
        brain, poser, proprio, pools, rec = self.one("STANDING", direction="EXT", noise=0.0)
        s = rf.trial_summary(rec, pools)
        p = s["pools"]["T1_left"]
        self.assertAlmostEqual(p["F_hold"] - p["F_rest"], 0.3 * (133.04 - 111.7), places=1)
        self.assertEqual(p["E_hold"], 0.0)
        self.assertEqual(s["pools"]["T1_right"]["F_hold"], 0.0)
        self.assertEqual(s["latency_ms"], 10.0)              # the first ramp step already lifts the claw drive
        self.assertIn("femur-tibia", s["joints"])
        brain, poser, proprio, pools, rec = self.one("STANDING", direction="FLEX", noise=0.0)
        p = rf.trial_summary(rec, pools)["pools"]["T1_left"]
        self.assertGreater(p["E_hold"] - p["E_rest"], 0.0)
        self.assertEqual(p["F_hold"], 0.0)

    def test_determinism_and_seed_dependence(self):
        a = self.one(noise=0.5)[4]
        b = self.one(noise=0.5)[4]
        for f in ("leg_rates", "vnc_rate", "vnc_active", "proprio_rates", "touch", "q"):
            self.assertTrue(np.array_equal(a[f], b[f]), f)
        brain, poser, proprio, pools, vnc = fake_setup(noise=0.5)
        case = rf.Case("REAL", "T1_left", "EXT", rf.selection(proprio, "STANDING"))
        c = rf.run_open_batch(brain, poser, proprio, pools, vnc, [case], seed=1)[0]
        self.assertFalse(np.array_equal(a["leg_rates"], c["leg_rates"]))

    def test_serial_and_batch_paths_agree(self):
        a = self.one(batch=True, noise=0.5)[4]
        b = self.one(batch=False, noise=0.5)[4]
        self.assertTrue(np.array_equal(a["leg_rates"], b["leg_rates"]))
        self.assertTrue(np.array_equal(a["vnc_rate"], b["vnc_rate"]))

    def test_scrambled_wiring_applied_during_the_batch_and_reverted_after(self):
        brain, poser, proprio, pools, vnc = fake_setup()
        original = brain.indices
        recs = rf.run_arm(brain, poser, proprio, pools, vnc, "STANDING", seeds=(0,), legs=("T1_left",), verbose=False)
        self.assertEqual([r["condition"] for r in recs], ["REAL", "REAL", "SILENT", "SCRAMBLED", "SCRAMBLED", "SILENT-SCRAMBLED"])
        self.assertTrue(brain.indices is original)
        self.assertEqual(brain.rebuilds, 2)
        n = 110 * 3
        self.assertTrue(all(c["original"] for c in brain.calls[:n]))
        self.assertTrue(not any(c["original"] for c in brain.calls[n:]))
        # the toy reflex is off on the scramble, so the scrambled pools stay flat
        s_real = rf.trial_summary(recs[0], pools)["pools"]["T1_left"]
        s_scr = rf.trial_summary(recs[3], pools)["pools"]["T1_left"]
        self.assertGreater(s_real["F_hold"] - s_real["F_rest"], 1.0)
        self.assertLess(abs(s_scr["F_hold"] - s_scr["F_rest"]), 0.5)

    def test_npz_roundtrip_and_reanalysis_equal_the_run(self):
        brain, poser, proprio, pools, vnc = fake_setup()
        recs = rf.run_arm(brain, poser, proprio, pools, vnc, "STANDING", seeds=(0, 1), legs=("T1_left",), verbose=False)
        with tempfile.TemporaryDirectory() as td:
            p = rf.save_open_npz(recs, Path(td) / "x.npz", pools)
            back, sched = rf.load_open_npz(p)
        self.assertEqual(sched, rf.DEFAULT_SCHEDULE)
        self.assertEqual(len(back), len(recs))
        for r, b in zip(recs, back):
            self.assertEqual((r["condition"], r["leg"], r["direction"], r["seed"]), (b["condition"], b["leg"], b["direction"], b["seed"]))
            self.assertTrue(np.array_equal(r["leg_rates"], b["leg_rates"]))
            self.assertEqual(json.dumps(rf.trial_summary(r, pools), default=rf._json_default),
                             json.dumps(rf.trial_summary(b, pools), default=rf._json_default))

    def test_end_to_end_verdict_on_the_toy_reflex(self):
        brain, poser, proprio, pools, vnc = fake_setup(noise=0.2)
        recs = rf.run_arm(brain, poser, proprio, pools, vnc, "STANDING", seeds=(0, 1, 2), legs=rf.LEGS_TESTED, verbose=False)
        self.assertEqual(len(recs), 3 * 2 * 7)
        ev = rf.evaluate_arm([rf.trial_summary(r, pools) for r in recs], seeds=(0, 1, 2))
        self.assertEqual(ev["verdict"], "PASS", ev["why"])
        self.assertEqual(ev["R1"]["EXT_legs_passing"], list(rf.LEGS_TESTED))
        self.assertEqual(ev["R1"]["FLEX_legs_passing"], list(rf.LEGS_TESTED))
        self.assertTrue(ev["R2"]["passed"] and ev["R3"]["passed"] and ev["R4"]["passed"] and ev["R0"]["passed"])
        self.assertEqual(ev["R3"]["n_passing"], 0)
        # R5 on the same fake: the split by type code and the per-group statistic
        r5 = rf.run_r5(brain, poser, proprio, pools, vnc, seeds=(0, 1), legs=("T2_left",), verbose=False)
        self.assertEqual(len(r5), 20)        # 5 sub-populations x (REAL + its SILENT) x 2 seeds
        self.assertEqual([r["driven_cells"] for r in r5[:2]], [1, 1])       # SNpp50: one cell in the fake
        self.assertEqual([r["driven_cells"] for r in r5[2:4]], [2, 2])      # SNpp51: two
        self.assertEqual([r["driven_cells"] for r in r5[8:10]], [3, 3])     # club: all
        x = rf.evaluate_r5([rf.trial_summary(r, pools) for r in r5], seeds=(0, 1), legs=("T2_left",))
        self.assertIn("T2_left/claw_SNpp50", x["per_group"])
        self.assertFalse(x["gating"])


# ---- the metrics on hand-made rates ----------------------------------------------------------------------------

class TestMetrics(unittest.TestCase):
    def test_response_arithmetic(self):
        r = rf.response([3.0, 3.0, 3.0], [1.0, 1.0, 1.0])
        self.assertEqual(r["R"], 2.0)
        self.assertEqual(r["SE"], 0.0)
        r = rf.response([1.0, 3.0], [0.0, 0.0])
        self.assertEqual(r["R"], 2.0)
        self.assertAlmostEqual(r["SE"], np.sqrt(2.0) / np.sqrt(2))   # sd 1.414 / sqrt 2
        self.assertFalse(rf.response([1.0], [0.0])["evaluable"])
        self.assertFalse(rf.response([], [0.0])["evaluable"])
        self.assertTrue(rf.passes_sign(dict(evaluable=True, R=2.1, SE=1.0), "EXT"))
        self.assertFalse(rf.passes_sign(dict(evaluable=True, R=2.1, SE=1.1), "EXT"))
        self.assertTrue(rf.passes_sign(dict(evaluable=True, R=-2.1, SE=1.0), "FLEX"))
        self.assertFalse(rf.passes_sign(dict(evaluable=True, R=2.1, SE=1.0), "FLEX"))

    def test_r1_sign_on_hand_made_rates(self):
        s = synth_summaries(PASSING)
        ev = rf.evaluate_arm(s)
        per = ev["R1"]["per_case"]
        st = per["T1_left/EXT"]
        self.assertAlmostEqual(st["R"], 11.0, delta=0.5)         # dF - dE = 10 - (-1)
        self.assertAlmostEqual(st["flexor_part"], 10.0, delta=0.5)
        self.assertAlmostEqual(st["extensor_part"], -1.0, delta=0.5)
        self.assertLess(st["SE"], 0.3)
        self.assertTrue(st["passed"])
        self.assertAlmostEqual(per["T2_left/FLEX"]["R"], -5.0, delta=0.5)
        self.assertTrue(per["T2_left/FLEX"]["passed"])
        self.assertAlmostEqual(st["contralateral"]["R"], 1.1, delta=0.5)
        self.assertEqual(ev["verdict"], "PASS", ev["why"])
        self.assertEqual(ev["R1"]["EXT_legs_passing"], list(rf.LEGS_TESTED))

    def test_r1_fails_on_the_wrong_sign_and_on_noise(self):
        wrong = {(leg, "EXT"): (-10.0, 1.0) for leg in rf.LEGS_TESTED}
        ev = rf.evaluate_arm(synth_summaries(wrong))
        self.assertEqual(ev["R1"]["EXT_legs_passing"], [])
        self.assertEqual(ev["verdict"], "FAIL")
        self.assertIn("R1-EXT on 0 of 3 legs", ev["why"])
        ev = rf.evaluate_arm(synth_summaries({}, noise=3.0))
        self.assertEqual(ev["verdict"], "FAIL")
        two = dict(PASSING)
        two[("T3_left", "EXT")] = (0.0, 0.0)
        ev = rf.evaluate_arm(synth_summaries(two))
        self.assertEqual(ev["R1"]["EXT_legs_passing"], ["T1_left", "T2_left"])
        self.assertEqual(ev["verdict"], "PASS")

    def test_r2_locality(self):
        ev = rf.evaluate_arm(synth_summaries(PASSING, contra_frac=0.1))
        self.assertTrue(ev["R2"]["passed"] and ev["R2"]["defined"])
        self.assertEqual(len(ev["R2"]["per_case"]), 6)
        ev = rf.evaluate_arm(synth_summaries(PASSING, contra_frac=1.0))
        self.assertFalse(ev["R2"]["passed"])
        self.assertEqual(ev["verdict"], "FAIL")
        self.assertIn("R2", ev["why"])
        ev = rf.evaluate_arm(synth_summaries({}))
        self.assertFalse(ev["R2"]["defined"])

    def test_r3_control_scramble_passing_two_of_six_fails(self):
        scr = {("T1_left", "EXT"): (10.0, -1.0), ("T2_left", "EXT"): (10.0, -1.0)}
        ev = rf.evaluate_arm(synth_summaries(PASSING, scr_resp=scr))
        self.assertFalse(ev["R3"]["passed"])
        self.assertEqual(ev["R3"]["n_passing"], 2)
        self.assertEqual(ev["verdict"], "FAIL")
        self.assertIn("R3", ev["why"])
        one = {("T1_left", "EXT"): (10.0, -1.0)}
        ev = rf.evaluate_arm(synth_summaries(PASSING, scr_resp=one))
        self.assertTrue(ev["R3"]["passed"])
        self.assertEqual(ev["verdict"], "PASS")
        # a scramble never run: R3 is not evaluable and cannot pass
        s = [x for x in synth_summaries(PASSING) if "SCRAMBLED" not in x["condition"]]
        ev = rf.evaluate_arm(s)
        self.assertFalse(ev["R3"]["passed"])
        self.assertEqual(ev["verdict"], "FAIL")

    def test_r4_runaway_detection(self):
        def ignite(s):
            if s["condition"] == "REAL" and s["leg"] == "T2_left" and s["direction"] == "EXT" and s["seed"] == 2:
                s["vnc"]["active_frac_max_hold"] = 0.35
        ev = rf.evaluate_arm(synth_summaries(PASSING, override=ignite))
        self.assertFalse(ev["R4"]["passed"])
        self.assertTrue(ev["R4"]["tonic_ok"])
        self.assertEqual(ev["R4"]["n_real_failing"], 1)
        self.assertEqual(ev["verdict"], "NOT EVALUABLE")
        self.assertIn("R4", ev["why"])

        def rate_jump(s):
            if s["condition"] == "REAL" and s["seed"] == 0:
                s["vnc"]["rate_hold"] = 4.0 * s["vnc"]["rate_rest"] + 0.6
        ev = rf.evaluate_arm(synth_summaries(PASSING, override=rate_jump))
        self.assertEqual(ev["verdict"], "NOT EVALUABLE")

        def scramble_ignites(s):
            if s["condition"] == "SCRAMBLED":
                s["vnc"]["active_frac_max_hold"] = 0.5
        ev = rf.evaluate_arm(synth_summaries(PASSING, override=scramble_ignites))
        self.assertTrue(ev["R4"]["passed"])
        self.assertFalse(ev["R4"]["scrambled_passed"])
        self.assertEqual(ev["verdict"], "PASS")

    def test_tonic_ignition_makes_the_arm_not_evaluable(self):
        def tonic(s):
            if s["condition"] == "SILENT" and s["seed"] == 4:
                s["vnc"]["active_frac_max_rest"] = 0.12
        ev = rf.evaluate_arm(synth_summaries(PASSING, override=tonic))
        self.assertFalse(ev["R4"]["tonic_ok"])
        self.assertEqual(ev["verdict"], "NOT EVALUABLE")
        self.assertIn("tonic", ev["why"])

    def test_one_sided_and_pass_rule_order(self):
        ext_only = {(leg, "EXT"): (10.0, -1.0) for leg in rf.LEGS_TESTED}
        ev = rf.evaluate_arm(synth_summaries(ext_only))
        self.assertEqual(ev["verdict"], "ONE-SIDED")
        self.assertEqual(ev["flags"]["R1_EXT"], True)
        self.assertEqual(ev["flags"]["R1_FLEX"], False)
        flex_only = {(leg, "FLEX"): (-1.0, 4.0) for leg in rf.LEGS_TESTED}
        self.assertEqual(rf.evaluate_arm(synth_summaries(flex_only))["verdict"], "FAIL")
        # NOT EVALUABLE outranks PASS, whatever R1-R3 say
        def tonic(s):
            if s["condition"] == "SILENT":
                s["vnc"]["active_frac_max_rest"] = 0.5
        self.assertEqual(rf.evaluate_arm(synth_summaries(PASSING, override=tonic))["verdict"], "NOT EVALUABLE")
        # too few seeds: no SE, nothing evaluable
        ev = rf.evaluate_arm(synth_summaries(PASSING, seeds=(0,)))
        self.assertEqual(ev["verdict"], "FAIL")
        self.assertEqual(ev["R1"]["n_evaluable"], 0)
        self.assertEqual(rf.evaluate_arm([])["verdict"], "NOT RUN")

    def test_local_arm_uses_the_legs_own_silent_trial(self):
        s = synth_summaries(PASSING, seeds=(0, 1))
        for x in s:
            if x["condition"].startswith("SILENT"):
                x["leg"] = "T1_left"          # a LOCAL-style silent trial named for one leg only
        ev = rf.evaluate_arm(s)
        self.assertTrue(ev["R1"]["per_case"]["T1_left/EXT"]["evaluable"])
        self.assertFalse(ev["R1"]["per_case"]["T2_left/EXT"]["evaluable"])


# ---- the closed loop -------------------------------------------------------------------------------------------

class FakeKneeBody:
    """One first-order knee per leg: q += dt (G ctrl - K q); everything else stands still."""

    def __init__(self, G=20.0, K=5.0, height=0.132, warn_at=None):
        self.G, self.K, self.h = G, K, height
        self.warn_at = warn_at
        self.n_clipped = 0
        self.model = None
        self.reset()

    def reset(self):
        self.q = OrderedDict((n, 0.0) for l in LEG6 for n in (rf.knee_joint(l), f"coxa_{l}"))
        self.qd = OrderedDict((n, 0.0) for l in LEG6 for n in (rf.knee_joint(l), f"coxa_{l}"))
        self.ctrl = OrderedDict((rf.knee_joint(l), 0.0) for l in LEG6)
        self.t = 0.0
        self.n_clipped = 0

    def joints(self):
        return [OrderedDict(name=n, actuator=n, ctrl_range=[-1.0, 1.0], axis=None, leg=n.split("_")[1], side=n.split("_")[2][0].upper(),
                            joint_type="femur-tibia", dof="extend", rest=0.0) for n in self.ctrl]

    def set_ctrl(self, ctrl):
        for k, v in ctrl.items():
            if k not in self.ctrl:
                raise KeyError(k)
            y = min(1.0, max(-1.0, float(v)))
            if y != float(v):
                self.n_clipped += 1
            self.ctrl[k] = y

    def step(self, dt):
        self.t += dt
        if self.warn_at is not None and self.t >= self.warn_at:
            raise RuntimeError("MuJoCo warned during step (fake)")
        for k in self.ctrl:
            dq = dt * (self.G * self.ctrl[k] - self.K * self.q[k])
            self.q[k] += dq
            self.qd[k] = dq / dt

    def state(self):
        return OrderedDict(joint_angles=OrderedDict(self.q), joint_velocities=OrderedDict(self.qd),
                           contacts=OrderedDict((rf.short_leg(l), 0.16) for l in LEG6), body_height=self.h,
                           body_pitch=0.0, body_roll=0.0)


class FakeCoupling:
    """The coupling's surface: pools with .index_array, record(), pool_rates(), step() -> {tibia_*: (F - E)/450 * sign}."""

    def __init__(self, pools, sign=-1.0):
        self.pools = OrderedDict()
        for leg6 in LEG6:
            self.pools[f"{rf.short_leg(leg6)}:femur-tibia:flexor"] = types.SimpleNamespace(index_array=pools.knee[(leg6, "flexor")])
            self.pools[f"{rf.short_leg(leg6)}:femur-tibia:extensor"] = types.SimpleNamespace(index_array=pools.knee[(leg6, "extensor")])
        self.sign = sign
        self.n_reset = 0

    def reset(self):
        self.n_reset += 1

    def record(self):
        return {k: p.index_array for k, p in self.pools.items()}

    def pool_rates(self, out):
        return {k: float(np.mean(out[k])) for k in self.pools}

    def step(self, hz, dt):
        ctrl = OrderedDict()
        for leg6 in LEG6:
            s = rf.short_leg(leg6)
            ctrl[rf.knee_joint(leg6)] = self.sign * (hz[f"{s}:femur-tibia:flexor"] - hz[f"{s}:femur-tibia:extensor"]) / 450.0
        return ctrl


def synth_closed_rec(direction="EXT", q_pre=0.05, peak=0.3, tau=0.1, seed=0, cord_ctrl=-0.02, condition="CORD", height=0.132, n=80):
    """A knee that is displaced by `peak` at the pulse's end and relaxes exponentially with `tau`."""
    t = (np.arange(n) + 1) * 0.01
    q = np.full(n, q_pre)
    k1 = 35
    q[30:35] = q_pre + np.linspace(0.2, 1.0, 5) * peak * rf.DIRECTION_SIGN[direction]
    q[k1:] = q_pre + peak * rf.DIRECTION_SIGN[direction] * np.exp(-(t[k1:] - t[k1 - 1]) / tau)
    return OrderedDict(condition=condition, leg="T1_left", direction=direction, seed=seed, amp=0.2, time=t, q=q,
                       qvel=np.gradient(q, 0.01), ctrl_cord=np.where(np.arange(n) >= 30, cord_ctrl, 0.0),
                       ctrl_pulse=np.zeros(n), ctrl_applied=np.zeros(n), force=np.zeros(n),
                       body_height=np.full(n, height), body_pitch=np.zeros(n), body_roll=np.zeros(n),
                       n_clipped=np.zeros(n, dtype=np.int64), F=np.zeros(n), E=np.zeros(n), vnc_rate=np.zeros(n),
                       vnc_active=np.zeros(n, dtype=np.int64), touch=np.zeros((n, 6)), wall_s=np.zeros(n),
                       initial_height=0.132, error="", n_steps_done=n)


class TestClosedLoop(unittest.TestCase):
    def test_closed_trial_metrics_on_a_synthetic_knee(self):
        m = rf.closed_trial_metrics(synth_closed_rec(peak=0.3, tau=0.1))
        self.assertAlmostEqual(m["q_pre"], 0.05)
        self.assertAlmostEqual(m["peak"], 0.3, places=6)
        self.assertEqual(m["t_peak_s"], 0.35)
        self.assertTrue(m["evaluable"], m["reason"])
        # X = mean over 350-650 ms of |q - q_pre| = 0.3 mean(exp(-(t - 0.35)/0.1)) over 30 steps
        t = (np.arange(35, 65) + 1) * 0.01
        self.assertAlmostEqual(m["X"], float(np.mean(0.3 * np.exp(-(t - 0.35) / 0.1))), places=6)
        self.assertAlmostEqual(m["t_below_25pct_s"], 0.35 + 0.1 * np.log(4), delta=0.011)
        self.assertTrue(m["c0_opposes_pulse"])
        self.assertLess(m["residual"], 0.01)
        slow = rf.closed_trial_metrics(synth_closed_rec(peak=0.3, tau=10.0))
        self.assertEqual(slow["t_below_25pct_s"], "never")
        self.assertGreater(slow["X"], m["X"])
        fell = rf.closed_trial_metrics(synth_closed_rec(height=0.05))
        self.assertFalse(fell["evaluable"])
        self.assertIn("height", fell["reason"])
        flex = rf.closed_trial_metrics(synth_closed_rec(direction="FLEX", cord_ctrl=+0.02))
        self.assertTrue(flex["c0_opposes_pulse"])
        self.assertFalse(rf.closed_trial_metrics(synth_closed_rec(direction="FLEX", cord_ctrl=-0.02))["c0_opposes_pulse"])

    def test_c1_arithmetic(self):
        c = rf.c1_return([0.10, 0.11, 0.09, 0.10, 0.11, 0.09], [0.20] * 6)
        self.assertTrue(c["passed"])
        self.assertAlmostEqual(c["difference"], 0.10)
        self.assertAlmostEqual(c["SE"], np.std([0.10, 0.11, 0.09] * 2, ddof=1) / np.sqrt(6))
        self.assertAlmostEqual(c["passive_sd"], 0.0)
        self.assertFalse(rf.c1_return([0.20, 0.21, 0.19], [0.20] * 3)["passed"])
        self.assertFalse(rf.c1_return([0.30, 0.31, 0.29], [0.20] * 3)["passed"])      # slower, not faster
        self.assertFalse(rf.c1_return([0.1], [0.2])["evaluable"])
        self.assertFalse(rf.c1_return([], [0.2])["evaluable"])
        # a passive spread widens the SE
        loose = rf.c1_return([0.10, 0.11, 0.09], [0.12, 0.20, 0.28])
        tight = rf.c1_return([0.10, 0.11, 0.09], [0.20, 0.20, 0.20])
        self.assertGreater(loose["SE"], tight["SE"])

    def test_pulse_ladder_rule(self):
        table = [(0.02, 0.02), (0.05, 0.05), (0.1, 0.1), (0.2, 0.2), (0.5, 0.5), (1.0, 1.0)]
        self.assertEqual(rf.pulse_amplitude(table)["amp"], 0.2)
        self.assertEqual(rf.pulse_amplitude([(a, 2 * p) for a, p in table])["amp"], 0.2)   # 0.4 vs 0.2: 0.4 is closer to 0.314
        low = rf.pulse_amplitude([(a, 0.05 * p) for a, p in table])
        self.assertFalse(low["evaluable"])
        self.assertIsNone(low["amp"])
        self.assertEqual(rf.pulse_amplitude([(0.02, 0.05), (0.05, float("nan")), (0.1, 0.31)])["amp"], 0.1)

    def test_calibration_on_a_fake_body(self):
        cal = rf.calibrate_pulse(FakeKneeBody(G=20.0, K=5.0), "T1_left", "EXT")
        self.assertTrue(cal["evaluable"])
        self.assertEqual(len(cal["table"]), 6)
        peaks = [p for _, p in cal["table"]]
        self.assertTrue(all(b > a for a, b in zip(peaks, peaks[1:])))
        self.assertEqual(cal["amp"], min(rf.CL_LADDER, key=lambda a: abs(dict(cal["table"])[a] - rf.CL_TARGET_RAD)))
        weak = rf.calibrate_pulse(FakeKneeBody(G=0.5, K=5.0), "T1_left", "FLEX")
        self.assertFalse(weak["evaluable"])

    def test_run_closed_trial_plumbing(self):
        brain, poser, proprio, pools, vnc = fake_setup()
        body = FakeKneeBody()
        coupling = FakeCoupling(pools)
        sel = rf.selection(proprio, "STANDING")
        rec = rf.run_closed_trial(body, "T2_left", "EXT", 0.2, seed=1, brain=brain, coupling=coupling, proprio=proprio,
                                  sel=sel, pools=pools, vnc_idx=vnc, cord=True)
        self.assertEqual(rec["n_steps_done"], 80)
        self.assertEqual(len(brain.calls), 80)
        self.assertEqual([c["state"] for c in brain.calls[:3]], [None, 1, 2])
        self.assertTrue(np.all(rec["ctrl_pulse"][30:35] == 0.2) and np.all(rec["ctrl_pulse"][:30] == 0) and np.all(rec["ctrl_pulse"][35:] == 0))
        self.assertTrue(np.allclose(rec["ctrl_applied"], rec["ctrl_cord"] + rec["ctrl_pulse"]))
        self.assertEqual(coupling.n_reset, 1)
        self.assertGreater(rec["q"][34], rec["q"][29])          # the pulse opened the knee
        self.assertEqual(rec["ctrl_names"][0], "tibia_T1_left")
        self.assertEqual(rec["ctrl_all"].shape, (80, 6))
        passive = rf.run_closed_trial(body, "T2_left", "FLEX", 0.2, seed=1, cord=False)
        self.assertEqual(len(brain.calls), 80)                   # no brain call in PASSIVE
        self.assertTrue(np.all(passive["ctrl_cord"] == 0))
        self.assertTrue(np.all(passive["ctrl_pulse"][30:35] == -0.2))
        self.assertLess(passive["q"][34], 0.0)
        # a MuJoCo warning (strict body) ends the trial as not evaluable
        bad = rf.run_closed_trial(FakeKneeBody(warn_at=0.5), "T1_left", "EXT", 0.2, cord=False)
        self.assertIn("warned", bad["error"])
        self.assertLess(bad["n_steps_done"], 80)
        self.assertFalse(rf.closed_trial_metrics(bad)["evaluable"])

    def test_closed_loop_verdict(self):
        def metrics(x_cord, x_passive, legs=rf.LEGS_TESTED, directions=rf.DIRECTIONS, evaluable=True):
            out = []
            for leg in legs:
                for d in directions:
                    for s in range(6):
                        out.append(OrderedDict(condition="CORD", leg=leg, direction=d, seed=s, amp=0.2, X=x_cord[leg] + 0.005 * (s % 3),
                                               peak=0.3, residual=0.01, t_below_25pct_s=0.5, c0_ctrl_cord_mean=-0.02, c0_opposes_pulse=True,
                                               c3_drift_pre=0.0, c3_ctrl_cord_pre_mean=0.0, evaluable=evaluable, reason="" if evaluable else "fell"))
                        out.append(OrderedDict(condition="PASSIVE", leg=leg, direction=d, seed=s, amp=0.2, X=x_passive,
                                               peak=0.3, residual=0.05, t_below_25pct_s="never", c0_ctrl_cord_mean=0.0, c0_opposes_pulse=False,
                                               c3_drift_pre=0.0, c3_ctrl_cord_pre_mean=0.0, evaluable=True, reason=""))
            return out
        v = rf.closed_loop_verdict(metrics({"T1_left": 0.10, "T2_left": 0.10, "T3_left": 0.20}, 0.20))
        self.assertTrue(v["passed"])
        self.assertEqual(v["EXT_legs_passing"], ["T1_left", "T2_left"])
        self.assertEqual(v["verdict"], "CLOSED-LOOP PASS")
        v = rf.closed_loop_verdict(metrics({"T1_left": 0.10, "T2_left": 0.20, "T3_left": 0.20}, 0.20))
        self.assertFalse(v["passed"])
        v = rf.closed_loop_verdict(metrics({"T1_left": 0.10, "T2_left": 0.10, "T3_left": 0.20}, 0.20, directions=("EXT",)), one_sided=True)
        self.assertTrue(v["passed"])
        self.assertEqual(v["directions"], ["EXT"])
        v = rf.closed_loop_verdict(metrics({"T1_left": 0.10, "T2_left": 0.10, "T3_left": 0.10}, 0.20, evaluable=False))
        self.assertFalse(v["passed"])
        self.assertFalse(v["per_case"]["T1_left/EXT"]["C2"]["passed"])

    def test_closed_loop_is_gated_on_the_open_verdict(self):
        brain, poser, proprio, pools, vnc = fake_setup()
        for verdict in ("FAIL", "NOT EVALUABLE", "NOT RUN"):
            r = rf.run_closed_loop(brain, proprio, pools, vnc, verdict)
            self.assertFalse(r["run"])
            self.assertIn(verdict, r["reason"])


# ---- the result document ------------------------------------------------------------------------------------------

class TestResult(unittest.TestCase):
    def test_summarise_carries_the_protocol_md5_and_the_standing_verdict(self):
        s = synth_summaries(PASSING)
        s_local = [dict(x, arm="LOCAL") for x in synth_summaries({})]
        res = rf.summarise(OrderedDict(STANDING=s, LOCAL=s_local), not_run={"V2": "no switches"})
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["arms"]["STANDING"]["name"], "PASS")
        self.assertEqual(res["arms"]["LOCAL"]["name"], "FAIL-LOCAL")
        self.assertEqual(res["arms"]["V2"]["verdict"], "NOT RUN")
        if rf.PROTOCOL.exists():
            self.assertEqual(res["protocol"]["md5"], hashlib.md5(rf.PROTOCOL.read_bytes()).hexdigest())
        self.assertEqual(res["constants"]["deviations"], rf.DEVIATIONS)
        self.assertFalse(res["closed_loop"]["run"])
        self.assertEqual(res["n_trials"], len(s) + len(s_local))
        text = json.dumps(res, default=rf._json_default)
        self.assertIn("NOT EVALUABLE", json.dumps(rf.VERDICTS))
        self.assertIn("SILENT in the LOCAL arm", text)

    def test_local_verdict_named_when_standing_is_not_evaluable(self):
        def tonic(x):
            if x["condition"] == "SILENT":
                x["vnc"]["active_frac_max_rest"] = 0.5
        res = rf.summarise(OrderedDict(STANDING=synth_summaries(PASSING, override=tonic),
                                       LOCAL=[dict(x, arm="LOCAL") for x in synth_summaries(PASSING)]))
        self.assertEqual(res["verdict"], "NOT EVALUABLE")
        self.assertEqual(res["arms"]["LOCAL"]["name"], "PASS-LOCAL")
        self.assertIn("PASS-LOCAL", res["verdict_note"])

    def test_write_result_and_v2_switch_parsing(self):
        res = rf.summarise(OrderedDict(STANDING=synth_summaries(PASSING, seeds=(0, 1))))
        with tempfile.TemporaryDirectory() as td:
            p = rf.write_result(res, Path(td) / "r.json")
            back = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(back["verdict"], res["verdict"])
        self.assertEqual(rf.parse_v2(["delay_ms=1.4", "depress=0.78,893"]), {"delay_ms": 1.4, "depress": (0.78, 893.0)})
        self.assertIsNone(rf.parse_v2([]))
        with self.assertRaises(ValueError):
            rf.parse_v2(["gain=2"])
        b = FakeBrain()
        rf.set_v2(b, None, True)                 # a stock brain with no switches is left alone
        self.assertFalse(hasattr(b, "delay_ms"))

    def test_analyze_from_saved_npz_without_a_brain(self):
        brain, poser, proprio, pools, vnc = fake_setup()
        recs = rf.run_arm(brain, poser, proprio, pools, vnc, "STANDING", seeds=(0, 1), legs=("T1_left",), verbose=False)
        with tempfile.TemporaryDirectory() as td:
            rf.save_open_npz(recs, rf.npz_path("STANDING", Path(td)), pools)
            res = rf.analyze(Path(td), pools=pools)
            self.assertTrue((Path(td) / "reflex_openloop.json").exists())
            self.assertTrue((Path(td) / "reflex.png").exists() and (Path(td) / "reflex_openloop.png").exists())
        self.assertEqual(res["arms"]["STANDING"]["n_trials"], 12)
        self.assertEqual(res["arms"]["STANDING"]["legs"], ["T1_left"])
        self.assertEqual(res["arms"]["STANDING"]["R1"]["per_case"]["T1_left/EXT"]["n"], 2)
        self.assertEqual(res["schedule"], rf.DEFAULT_SCHEDULE.to_json())

    def test_closed_npz_roundtrip_and_figure(self):
        recs = [synth_closed_rec(seed=s, condition=c) for s in range(2) for c in ("CORD", "PASSIVE")]
        for r in recs:
            r["ctrl_names"], r["ctrl_all"] = ["tibia_T1_left"], np.zeros((80, 1))
        metrics = [rf.closed_trial_metrics(r) for r in recs]
        v = rf.closed_loop_verdict(metrics, legs=("T1_left",))
        res = OrderedDict(run=True, verdict=v["verdict"], rule=v["rule"], verdicts=v)
        with tempfile.TemporaryDirectory() as td:
            p = rf.save_closed_npz(recs, Path(td) / "c.npz")
            back = rf.load_closed_npz(p)
            self.assertEqual(len(back), 4)
            self.assertTrue(np.array_equal(back[0]["q"], recs[0]["q"]))
            self.assertEqual(back[1]["condition"], "PASSIVE")
            f = rf.figure_closed(back, res, Path(td) / "c.png", legs=("T1_left",))
            self.assertTrue(f.exists() and f.stat().st_size > 1000)

    def test_figure_from_fake_records(self):
        brain, poser, proprio, pools, vnc = fake_setup()
        recs = rf.run_arm(brain, poser, proprio, pools, vnc, "STANDING", seeds=(0, 1), legs=("T1_left",), verbose=False)
        res = rf.summarise(OrderedDict(STANDING=[rf.trial_summary(r, pools) for r in recs]), seeds=(0, 1), legs=("T1_left",))
        with tempfile.TemporaryDirectory() as td:
            p = rf.figure_open(recs, res, pools, Path(td) / "f.png", legs=("T1_left",), also=None)
            self.assertTrue(p.exists() and p.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
