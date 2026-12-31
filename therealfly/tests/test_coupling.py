"""
Stage 2 coupling checks, written against a synthetic motor map and a
FakeBody so that every rule has a case whether or not the real map exists:
pairing picks the flexor and extensor pools per joint and leg and never
mixes legs or sides; a joint with one pool is driven against rest; ctrl is
clipped, low-passed with tau = 20 ms (63.2% at 20 ms, by construction of
the exact filter) and linear in K; unmapped joints are listed and the body
never receives a ctrl for them; the coupling map is the same bytes twice.

The last class reads the real build/motor_map.json and body/actuators.json
when they exist and records what the real map gives (skips otherwise). No
brain is loaded anywhere here.
"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from body import coupling as cp


# --- a body with first-order dynamics ------------------------------------

class FakeBody(cp.Body):
    """
    Each actuator's ctrl is a target its joint relaxes toward with a 50 ms
    time constant. Enough to see ctrl move a joint and to catch any ctrl
    sent to an actuator that should never be driven.
    """
    TAU_BODY_S = 0.05

    def __init__(self, joints):
        self._joints = [cp.normalise_joint(j) for j in joints]
        self._by_act = {j["actuator"]: j for j in self._joints}
        self.angles = {j["name"]: j["rest"] for j in self._joints}
        self.velocities = {j["name"]: 0.0 for j in self._joints}
        self.ctrl = {}
        self.driven = set()
        self.t = 0.0

    def joints(self):
        return [dict(j) for j in self._joints]

    def set_ctrl(self, ctrl):
        for a, v in ctrl.items():
            if a not in self._by_act:
                raise KeyError(a)
            self.ctrl[a] = float(v)
            self.driven.add(a)

    def step(self, dt_s):
        for j in self._joints:
            target = self.ctrl.get(j["actuator"], j["rest"])
            before = self.angles[j["name"]]
            self.angles[j["name"]] += (dt_s / self.TAU_BODY_S) * (target - before)
            self.velocities[j["name"]] = (self.angles[j["name"]] - before) / dt_s
        self.t += dt_s

    def state(self):
        return {
            "joint_angles": dict(self.angles),
            "joint_velocities": dict(self.velocities),
            "contacts": {f"{L}{S}": 0.16 for L in cp.LEGS for S in cp.SIDES},
            "body_height": 0.132, "body_pitch": 0.0, "body_roll": 0.0,
            "xy_position": (0.0, 0.0), "forward_velocity": 0.0,
        }

    def render(self, camera=None):
        return np.zeros((480, 640, 3), dtype=np.uint8)


# --- synthetic inputs -------------------------------------------------------

# ranges like the real T1 ones: asymmetric about a rest of 0
RANGES = {
    ("coxa", "abduct"): [-1.0, 0.7], ("coxa", "twist"): [-0.8, 0.8], ("coxa", "extend"): [-0.2, 1.7],
    ("femur", "twist"): [-1.0, 1.0], ("femur", "extend"): [-0.15, 2.0], ("tibia", "extend"): [-1.35, 1.3],
    ("tarsus", "extend"): [-0.7, 1.2], ("tarsus2", "tendon"): [-0.9, 0.9], ("claw", "adhesion"): [0.0, 1.0],
}


def fake_joints():
    """54 dofs, nine per leg, named like flybody's."""
    out = []
    for L in cp.LEGS:
        for S in ("left", "right"):
            for (seg, dof), rng in RANGES.items():
                if dof == "adhesion":
                    name, act = f"claw_{L}_{S}", f"adhere_claw_{L}_{S}"
                else:
                    name = f"{seg}_{L}_{S}" if dof in ("extend", "tendon") else f"{seg}_{dof}_{L}_{S}"
                    act = name
                out.append({"name": name, "actuator": act, "ctrl_range": list(rng), "axis": [1.0, 0.0, 0.0],
                            "leg": L, "side": S, "joint_type": cp.BODY_JOINT_TYPE[(seg, dof)], "dof": dof, "rest": 0.0})
    return out


def synthetic_motor_map():
    """
    A small stage-0-shaped map. Every leg and side has the knee, hip, coxa,
    reductor and long tendon pools; the tibia-tarsus pools exist on T1 (both),
    T2 (flexor only) and not on T3, so pairing, the single-pool rule and the
    unmapped case all occur. A few code-only neurons have no joint.
    """
    rows, idx = [], [1000]

    def add(leg, side, joint, muscle, group, conf, n):
        for _ in range(n):
            rows.append({"index": idx[0], "bodyId": 10 * idx[0], "type": muscle, "leg": leg, "side": side,
                         "joint": joint, "muscle": muscle, "muscle_group": group, "confidence": conf})
            idx[0] += 1

    for L in cp.LEGS:
        for S in cp.SIDES:
            add(L, S, "femur-tibia", "tibia flexor", "flexor", "high", 3)
            add(L, S, "femur-tibia", "accessory tibia flexor", "flexor", "high", 2)
            add(L, S, "femur-tibia", "tibia extensor", "extensor", "high", 2)
            add(L, S, "coxa-trochanter", "trochanter flexor", "flexor", "high", 2)
            add(L, S, "coxa-trochanter", "trochanter extensor", "extensor", "high", 1)
            add(L, S, "coxa-trochanter", "sternotrochanter", "extensor", "medium", 1)
            add(L, S, "thorax-coxa", "tergopleural promotor / pleural promotor", "other", "high", 2)
            add(L, S, "thorax-coxa", "pleural remotor / abductor", "other", "high", 2)
            add(L, S, "thorax-coxa", "sternal adductor", "other", "high", 1)
            add(L, S, "thorax-coxa", "sternal anterior rotator", "other", "high", 1)
            add(L, S, "thorax-coxa", "sternal posterior rotator", "other", "high", 2)
            add(L, S, "trochanter-femur", "femur reductor", "other", "high", 1)
            add(L, S, "pretarsus (long tendon)", "long tendon muscle 1 (in tibia)", "other", "medium", 1)
            add(L, S, "pretarsus (long tendon)", "long tendon muscle 2 (in femur)", "other", "medium", 1)
            if L == "T1":
                add(L, S, "tibia-tarsus", "tarsus depressor", "flexor", "medium", 2)
                add(L, S, "tibia-tarsus", "tarsus levator", "extensor", "medium", 1)
            if L == "T2":
                add(L, S, "tibia-tarsus", "tarsus depressor", "flexor", "medium", 2)
            add(L, S, None, None, "unknown", "low", 1)
    rows.append({"index": 5, "bodyId": 50, "type": "DLMn a, b", "leg": None, "side": "L", "joint": None,
                 "muscle": None, "muscle_group": "other", "confidence": "none"})
    return rows


def make(K=1.0, tau_s=cp.TAU_S, signs=None):
    return cp.Coupling(cp.MotorMap(synthetic_motor_map()), fake_joints(), K=K, tau_s=tau_s, signs=signs)


def settle(c, pool_hz, dt_s=0.01, seconds=1.0):
    ctrl = None
    for _ in range(int(round(seconds / dt_s))):
        ctrl = c.step(pool_hz, dt_s)
    return ctrl


# --- the motor map -----------------------------------------------------------

class TestMotorMapLoading(unittest.TestCase):
    def test_missing_file_names_the_sibling_module(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(cp.MotorMapMissing) as ctx:
                cp.MotorMap.load(Path(d) / "motor_map.json")
        msg = str(ctx.exception)
        self.assertIn("therealfly/motor_map.py", msg)
        self.assertIn("build/motor_map.json", msg)
        self.assertIsInstance(ctx.exception, FileNotFoundError)

    def test_load_from_file_roundtrip(self):
        rows = synthetic_motor_map()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "motor_map.json"
            p.write_text(json.dumps({"stage": 0, "provenance": {"x": 1}, "motor_neurons": rows}), encoding="utf-8")
            mm = cp.MotorMap.load(p)
        self.assertEqual(len(mm.neurons), len(rows))
        self.assertEqual(len(mm.leg_neurons), len(rows) - 1)
        self.assertEqual(mm.provenance, {"x": 1})
        self.assertEqual(len(mm.md5), 32)

    def test_pool_indices_sorted_unique_and_own_leg_side(self):
        mm = cp.MotorMap(synthetic_motor_map())
        p = mm.pool("T2", "R", "femur-tibia", "flexor", group="flexor")
        self.assertEqual(p.n, 5)
        self.assertEqual(list(p.indices), sorted(set(p.indices)))
        by_index = {n["index"]: n for n in mm.neurons}
        for i in p.indices:
            self.assertEqual((by_index[i]["leg"], by_index[i]["side"], by_index[i]["muscle_group"]), ("T2", "R", "flexor"))
        self.assertEqual(p.confidence, "high")
        self.assertIsNone(mm.pool("T3", "L", "tibia-tarsus", "flexor", group="flexor"))

    def test_rejects_bad_records(self):
        rows = synthetic_motor_map()
        with self.assertRaises(ValueError):
            cp.MotorMap(rows + [{"index": rows[0]["index"], "leg": "T1", "side": "L", "joint": None,
                                 "muscle": None, "muscle_group": "unknown", "confidence": "low"}])
        with self.assertRaises(ValueError):
            cp.MotorMap([{"leg": "T1"}])


# --- pairing -------------------------------------------------------------------

class TestPairing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = make()
        cls.mm = cls.c.motor_map
        cls.by_index = {n["index"]: n for n in cls.mm.neurons}

    def test_extend_joints_pair_flexor_plus_extensor_minus(self):
        for L in cp.LEGS:
            for S, side in (("L", "left"), ("R", "right")):
                for seg, jt in (("tibia", "femur-tibia"), ("femur", "coxa-trochanter")):
                    p = self.c.policies[f"{seg}_{L}_{side}"]
                    self.assertEqual(p.mode, "paired", p.actuator)
                    self.assertEqual(p.rule, "flexor-extensor by muscle_group")
                    want_plus = sorted(n["index"] for n in self.mm.leg_neurons
                                       if (n["leg"], n["side"], n["joint"], n["muscle_group"]) == (L, S, jt, "flexor"))
                    want_minus = sorted(n["index"] for n in self.mm.leg_neurons
                                        if (n["leg"], n["side"], n["joint"], n["muscle_group"]) == (L, S, jt, "extensor"))
                    self.assertEqual(list(p.plus.indices), want_plus, p.actuator)
                    self.assertEqual(list(p.minus.indices), want_minus, p.actuator)

    def test_pools_never_mix_legs_or_sides(self):
        for p in self.c.policies.values():
            for pool in (p.plus, p.minus):
                if pool is None:
                    continue
                self.assertEqual((pool.leg, pool.side), (p.leg, p.side), p.actuator)
                for i in pool.indices:
                    n = self.by_index[i]
                    self.assertEqual((n["leg"], n["side"], n["joint"]), (p.leg, p.side, p.joint_type), p.actuator)

    def test_coxa_dofs_split_by_muscle_name(self):
        ext, abd, twi = (self.c.policies[a] for a in ("coxa_T1_left", "coxa_abduct_T1_left", "coxa_twist_T1_left"))
        self.assertEqual((ext.mode, ext.rule), ("paired", "sub-pool by muscle name"))
        self.assertEqual(ext.plus.muscles, ("tergopleural promotor / pleural promotor",))
        self.assertEqual(ext.minus.muscles, ("pleural remotor / abductor",))
        self.assertEqual(abd.plus.muscles, ("pleural remotor / abductor",))
        self.assertEqual(abd.minus.muscles, ("sternal adductor",))
        self.assertEqual(twi.plus.muscles, ("sternal anterior rotator",))
        self.assertEqual(twi.minus.muscles, ("sternal posterior rotator",))

    def test_shared_pool_is_one_record_entry(self):
        ext, abd = self.c.policies["coxa_T1_left"], self.c.policies["coxa_abduct_T1_left"]
        self.assertEqual(ext.minus.key, abd.plus.key)
        rec = self.c.record()
        self.assertEqual(sum(1 for k in rec if k == ext.minus.key), 1)

    def test_single_pool_joints(self):
        red = self.c.policies["femur_twist_T2_right"]
        self.assertEqual((red.mode, red.plus.label, red.minus), ("single", "femur reductor", None))
        ltm = self.c.policies["adhere_claw_T3_left"]
        self.assertEqual((ltm.mode, ltm.plus.n, ltm.minus), ("single", 2, None))
        tar = self.c.policies["tarsus_T2_left"]
        self.assertEqual((tar.mode, tar.rule, tar.plus.label, tar.minus), ("single", "flexor-extensor by muscle_group", "flexor", None))
        self.assertIn("against rest", tar.reason)

    def test_unmapped_joints_listed_with_reasons(self):
        un = {p.actuator: p for p in self.c.unmapped}
        want = {f"tarsus2_{L}_{S}" for L in cp.LEGS for S in ("left", "right")} | {"tarsus_T3_left", "tarsus_T3_right"}
        self.assertEqual(set(un), want)
        self.assertIn("no rule", un["tarsus2_T1_left"].reason)
        self.assertIn("no flexor or extensor pool", un["tarsus_T3_left"].reason)
        self.assertEqual(len(self.c.mapped), 54 - 8)

    def test_confidence_is_min_of_rule_and_pools(self):
        self.assertEqual(self.c.policies["tibia_T1_left"].confidence, "high")
        self.assertEqual(self.c.policies["femur_T1_left"].confidence, "medium")   # sternotrochanter is medium
        self.assertEqual(self.c.policies["coxa_T1_left"].confidence, "medium")    # the rule is medium
        self.assertEqual(self.c.policies["femur_twist_T1_left"].confidence, "low")
        self.assertEqual(self.c.policies["tarsus2_T1_left"].confidence, "none")


# --- ctrl -------------------------------------------------------------------------

class TestCtrl(unittest.TestCase):
    def setUp(self):
        self.c = make()
        self.tib = self.c.policies["tibia_T1_left"]

    def hz(self, **pools):
        d = self.c.silent()
        d.update(pools)
        return d

    def test_zero_drive_holds_rest_everywhere(self):
        ctrl = settle(self.c, self.c.silent(), seconds=0.5)
        for a, v in ctrl.items():
            self.assertEqual(v, self.c.policies[a].rest, a)

    def test_full_flexor_drive_reaches_top_of_range(self):
        ctrl = settle(self.c, self.hz(**{self.tib.plus.key: 450.0}))
        self.assertAlmostEqual(ctrl["tibia_T1_left"], self.tib.ctrl_range[1], places=6)

    def test_full_extensor_drive_reaches_bottom_of_range(self):
        ctrl = settle(self.c, self.hz(**{self.tib.minus.key: 450.0}))
        self.assertAlmostEqual(ctrl["tibia_T1_left"], self.tib.ctrl_range[0], places=6)

    def test_drive_is_clipped(self):
        d900 = self.c.drive(self.hz(**{self.tib.plus.key: 900.0}))["tibia_T1_left"]
        d450 = self.c.drive(self.hz(**{self.tib.plus.key: 450.0}))["tibia_T1_left"]
        self.assertEqual((d900, d450), (1.0, 1.0))
        self.assertEqual(self.c.drive(self.hz(**{self.tib.minus.key: 2000.0}))["tibia_T1_left"], -1.0)
        for v in settle(self.c, self.hz(**{self.tib.plus.key: 5000.0})).values():
            self.assertLessEqual(v, 2.0 + 1e-9)

    def test_difference_of_rates_is_what_counts(self):
        u = self.c.drive(self.hz(**{self.tib.plus.key: 300.0, self.tib.minus.key: 210.0}))["tibia_T1_left"]
        self.assertAlmostEqual(u, 90.0 / 450.0)

    def test_K_scales_linearly(self):
        hz = {self.tib.plus.key: 90.0}
        u1 = make(K=1.0).drive(self.hz(**hz))["tibia_T1_left"]
        u_half = make(K=0.5).drive(self.hz(**hz))["tibia_T1_left"]
        u_quarter = make(K=0.25).drive(self.hz(**hz))["tibia_T1_left"]
        self.assertAlmostEqual(u1, 0.2)
        self.assertAlmostEqual(u_half, 0.1)
        self.assertAlmostEqual(u_quarter, 0.05)
        c2 = settle(make(K=2.0), self.hz(**hz))["tibia_T1_left"]
        c1 = settle(make(K=1.0), self.hz(**hz))["tibia_T1_left"]
        self.assertAlmostEqual(c2 - self.tib.rest, 2.0 * (c1 - self.tib.rest), places=6)

    def test_single_pool_rest_rule(self):
        tar = self.c.policies["tarsus_T2_left"]
        lo, hi = tar.ctrl_range
        ctrl = settle(self.c, self.hz(**{tar.plus.key: 90.0}))
        self.assertAlmostEqual(ctrl["tarsus_T2_left"], tar.rest + 0.2 * (hi - tar.rest), places=6)
        ctrl = settle(self.c, self.c.silent())
        # an exponential decay from 0.2 never reaches exactly zero; 1 s is 50 tau
        self.assertAlmostEqual(ctrl["tarsus_T2_left"], tar.rest, places=9)
        red = self.c.policies["femur_twist_T1_right"]
        ctrl = settle(self.c, self.hz(**{red.plus.key: 450.0}))
        self.assertAlmostEqual(ctrl["femur_twist_T1_right"], red.ctrl_range[1], places=6)
        # a single pool can only push one way from rest
        ctrl = self.c.drive(self.hz(**{red.plus.key: 450.0}))
        self.assertGreaterEqual(ctrl["femur_twist_T1_right"], 0.0)

    def test_sign_override_flips_one_joint(self):
        c = make(signs={"tibia_T1_left": -1.0})
        d = c.silent()
        d[self.tib.plus.key] = 90.0
        u = c.drive(d)
        self.assertAlmostEqual(u["tibia_T1_left"], -0.2)
        self.assertAlmostEqual(u["tibia_T1_right"], 0.0)
        with self.assertRaises(ValueError):
            make(signs={"no_such_actuator": -1.0})

    def test_range_mapping_is_linear_on_each_side_of_rest(self):
        self.assertAlmostEqual(cp.map_to_range(0.5, -1.35, 1.3, 0.0), 0.65)
        self.assertAlmostEqual(cp.map_to_range(-0.5, -1.35, 1.3, 0.0), -0.675)
        self.assertAlmostEqual(cp.map_to_range(0.0, -1.35, 1.3, 0.3), 0.3)
        self.assertAlmostEqual(cp.map_to_range(1.0, -1.35, 1.3, 0.3), 1.3)
        self.assertAlmostEqual(cp.map_to_range(-1.0, -1.35, 1.3, 0.3), -1.35)
        self.assertAlmostEqual(cp.map_to_range(7.0, 0.0, 1.0, 0.0), 1.0)

    def test_missing_pool_rate_is_an_error_not_silence(self):
        d = self.c.silent()
        del d[self.tib.plus.key]
        with self.assertRaises(KeyError):
            self.c.step(d, 0.01)


# --- the low-pass -----------------------------------------------------------------

class TestLowPass(unittest.TestCase):
    ONE_MINUS_E = 1.0 - math.exp(-1.0)

    def response(self, dt_s, t_s):
        c = make()
        d = c.silent()
        d[c.policies["tibia_T1_left"].plus.key] = 450.0
        for _ in range(int(round(t_s / dt_s))):
            c.step(d, dt_s)
        return c.filter_state["tibia_T1_left"]

    def test_step_response_63_percent_at_20ms_dt_10ms(self):
        self.assertAlmostEqual(self.response(0.010, 0.020), self.ONE_MINUS_E, places=9)

    def test_step_response_63_percent_at_20ms_dt_1ms(self):
        self.assertAlmostEqual(self.response(0.001, 0.020), self.ONE_MINUS_E, places=9)

    def test_step_response_at_10ms_and_100ms(self):
        self.assertAlmostEqual(self.response(0.010, 0.010), 1.0 - math.exp(-0.5), places=9)
        self.assertGreater(self.response(0.010, 0.100), 0.99)

    def test_alpha_is_exact_exponential(self):
        self.assertAlmostEqual(cp.lowpass_alpha(0.010, 0.020), 1.0 - math.exp(-0.5))
        self.assertEqual(cp.lowpass_alpha(0.010, 0.0), 1.0)

    def test_ctrl_follows_the_filtered_drive(self):
        c = make()
        d = c.silent()
        tib = c.policies["tibia_T1_left"]
        d[tib.plus.key] = 450.0
        c.step(d, 0.010)
        ctrl = c.step(d, 0.010)
        self.assertAlmostEqual(ctrl["tibia_T1_left"], tib.rest + self.ONE_MINUS_E * (tib.ctrl_range[1] - tib.rest), places=9)

    def test_reset_clears_state(self):
        c = make()
        d = c.silent()
        d[c.policies["tibia_T1_left"].plus.key] = 450.0
        settle(c, d, seconds=0.2)
        c.reset()
        self.assertEqual(set(c.filter_state.values()), {0.0})


# --- unmapped joints are never driven ----------------------------------------

class TestUnmappedNeverDriven(unittest.TestCase):
    def test_fake_body_receives_only_mapped_actuators(self):
        c = make()
        body = FakeBody(fake_joints())
        rng = np.random.default_rng(0)
        for _ in range(50):
            hz = {k: float(rng.uniform(0.0, 450.0)) for k in c.pools}
            body.set_ctrl(c.step(hz, 0.010))
            body.step(0.010)
        unmapped = {p.actuator for p in c.unmapped}
        self.assertEqual(body.driven & unmapped, set())
        self.assertEqual(body.driven, {p.actuator for p in c.mapped})
        for p in c.unmapped:
            self.assertEqual(body.angles[p.joint], p.rest, p.joint)
        # a mapped joint did move from rest (the sign depends on which random pool won)
        self.assertNotEqual(body.state()["joint_angles"]["tibia_T1_left"], c.policies["tibia_T1_left"].rest)

    def test_fake_body_meets_the_interface(self):
        body = FakeBody(fake_joints())
        self.assertEqual(len(body.joints()), 54)
        s = body.state()
        for k in ("joint_angles", "joint_velocities", "contacts", "body_height", "body_pitch",
                  "body_roll", "xy_position", "forward_velocity"):
            self.assertIn(k, s)
        self.assertEqual(body.render().shape, (480, 640, 3))
        with self.assertRaises(ValueError):
            cp.normalise_joint({"name": "x", "actuator": "x", "ctrl_range": [1, 0], "leg": "T1", "side": "L", "joint_type": "femur-tibia"})


# --- the brain-side interface ----------------------------------------------------

class TestRecordInterface(unittest.TestCase):
    def test_record_arrays_are_sorted_int64(self):
        c = make()
        rec = c.record()
        self.assertEqual(set(rec), set(c.pools))
        for k, arr in rec.items():
            self.assertEqual(arr.dtype, np.int64)
            self.assertTrue(np.all(np.diff(arr) > 0), k)
        self.assertTrue(np.all(np.diff(c.motor_indices) > 0))
        self.assertEqual(len(c.motor_indices), sum(1 for n in c.motor_map.leg_neurons if n["joint"] is not None))

    def test_pool_rates_are_means_of_per_neuron_hz(self):
        c = make()
        run_out = {k: np.arange(len(arr), dtype=np.float64) * 100.0 for k, arr in c.record().items()}
        run_out["_total_hz"] = 0.1
        hz = c.pool_rates(run_out)
        for k, arr in c.record().items():
            self.assertAlmostEqual(hz[k], 100.0 * (len(arr) - 1) / 2.0, msg=k)
        with self.assertRaises(KeyError):
            c.pool_rates({"_total_hz": 0.1})

    def test_step_from_run(self):
        c = make()
        tib = c.policies["tibia_T1_left"]
        run_out = {k: np.zeros(len(arr)) for k, arr in c.record().items()}
        run_out[tib.plus.key][:] = 450.0
        ctrl = None
        for _ in range(100):
            ctrl = c.step_from_run(run_out, 0.010)
        self.assertAlmostEqual(ctrl["tibia_T1_left"], tib.ctrl_range[1], places=6)


# --- the coupling map --------------------------------------------------------------

class TestCouplingMapJson(unittest.TestCase):
    def test_two_writes_are_identical_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = Path(d) / "a.json", Path(d) / "b.json"
            cp.write_coupling_map(make(), p1)
            cp.write_coupling_map(make(), p2)
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            self.assertEqual(cp.to_json(make().to_document()), p1.read_text(encoding="utf-8"))

    def test_document_lists_every_decision(self):
        c = make()
        doc = json.loads(cp.to_json(c.to_document()))
        self.assertEqual(doc["stage"], 2)
        self.assertEqual(doc["summary"]["n_joints"], 54)
        self.assertEqual(doc["summary"]["n_mapped"], 46)
        self.assertEqual(doc["summary"]["n_unmapped"], 8)
        self.assertEqual(doc["summary"]["n_single"], 2 * 6 + 2)   # reductor + adhesion per leg, tarsus T2 x2
        self.assertEqual(sorted(u["actuator"] for u in doc["unmapped"]), sorted(p.actuator for p in c.unmapped))
        self.assertEqual(doc["constants"]["rate_scale_hz"], 450.0)
        self.assertEqual(doc["constants"]["tau_s"], 0.02)
        self.assertEqual(doc["constants"]["K"], 1.0)
        self.assertEqual(len(doc["joints"]), 46)
        for j in doc["joints"]:
            self.assertIn(j["confidence"], cp.CONFIDENCE_ORDER)
            self.assertIn(j["plus"] or j["minus"], doc["pools"])
        self.assertEqual(doc["motor_neurons_unused"]["n"], 6)
        self.assertEqual(doc["provenance"]["motor_map"], "in-memory")

    def test_document_has_no_clock(self):
        text = cp.to_json(make().to_document()).lower()
        for word in ("timestamp", "date", "written_at", "2026"):
            self.assertNotIn(word, text)

    def test_signs_are_written(self):
        doc = make(signs={"tibia_T1_left": -1.0}).to_document()
        self.assertEqual(doc["constants"]["signs_overridden"], {"tibia_T1_left": -1.0})
        self.assertEqual([j["sign"] for j in doc["joints"] if j["actuator"] == "tibia_T1_left"], [-1.0])

    def test_sign_source_is_written_per_joint_and_the_placeholders_are_listed(self):
        c = make(signs={"tibia_T1_left": -1.0, "tibia_T1_right": 1.0})
        doc = c.to_document()
        src = {j["actuator"]: j["sign_source"] for j in doc["joints"]}
        self.assertEqual(src["tibia_T1_left"], "measured")
        self.assertEqual(src["tibia_T1_right"], "measured")
        self.assertEqual(src["femur_T1_left"], "placeholder")
        unmeasured = doc["constants"]["signs_unmeasured"]
        self.assertNotIn("tibia_T1_left", unmeasured)
        self.assertIn("femur_T1_left", unmeasured)
        self.assertEqual(unmeasured, sorted(unmeasured))
        self.assertEqual(unmeasured, c.signs_unmeasured)
        self.assertEqual(doc["constants"]["signs_source"], "given")
        self.assertEqual(make().to_document()["constants"]["signs_source"], "none (SIGN_DEFAULT on every joint)")
        d = c.describe()
        self.assertEqual(d["n_signs_measured"], 2)
        self.assertEqual(d["signs_unmeasured_mapped"], unmeasured)
        with self.assertRaises(ValueError):
            make(signs={"tibia_T1_left": 0.5})


# --- the real map, when it is there --------------------------------------------

class TestRealMotorMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not cp.MOTOR_MAP_PATH.exists() or not cp.ACTUATORS_JSON.exists():
            raise unittest.SkipTest("build/motor_map.json or body/actuators.json not built yet")
        cls.mm = cp.MotorMap.load()
        cls.c = cp.Coupling(cls.mm, cp.joints_from_actuators_json(mode="force"))

    def test_every_named_leg_motor_neuron_is_in_a_pool(self):
        named = {int(n["index"]) for n in self.mm.leg_neurons if n["joint"] is not None}
        self.assertEqual(set(int(i) for i in self.c.motor_indices), named)
        doc = self.c.to_document()
        self.assertEqual(doc["motor_neurons_unused"]["n"], len(self.mm.leg_neurons) - len(named))

    def test_flybody_dofs_from_the_inventory(self):
        self.assertEqual(len(self.c.policies), 54)
        self.assertEqual(sum(p.mapped for p in self.c.policies.values()), 44)
        un = sorted(p.actuator for p in self.c.unmapped)
        self.assertEqual(un, sorted([f"tarsus2_{L}_{S}" for L in cp.LEGS for S in ("left", "right")]
                                    + [f"tarsus_{L}_{S}" for L in ("T2", "T3") for S in ("left", "right")]))
        for L in cp.LEGS:
            for S in ("left", "right"):
                for seg in ("tibia", "femur", "coxa_abduct", "coxa_twist"):
                    self.assertEqual(self.c.policies[f"{seg}_{L}_{S}"].mode, "paired", (seg, L, S))
                self.assertEqual(self.c.policies[f"femur_twist_{L}_{S}"].mode, "single")
                self.assertEqual(self.c.policies[f"adhere_claw_{L}_{S}"].mode, "single")
                # the coxa swing is paired exactly where the map names a promotor on that
                # leg and side (MEASURED: T1 only, 4 per side); elsewhere the remotor pulls alone
                has_promotor = bool(self.mm.select(L, S[0].upper(), "thorax-coxa", muscle_pattern="promotor"))
                swing = self.c.policies[f"coxa_{L}_{S}"]
                self.assertEqual(swing.mode, "paired" if has_promotor else "single", (L, S))
                if not has_promotor:
                    self.assertIsNone(swing.plus)
                    self.assertEqual(swing.minus.label, "remotor / abductor")
        # every mapped policy is paired iff both pools exist: no third state hides in "mode"
        for p in self.c.mapped:
            self.assertEqual(p.mode == "paired", p.plus is not None and p.minus is not None, p.actuator)

    def test_force_and_position_modes_only_change_range_and_rest(self):
        pos = cp.Coupling(self.mm, cp.joints_from_actuators_json(mode="position"))
        for a, p in self.c.policies.items():
            q = pos.policies[a]
            self.assertEqual((p.mode, p.plus, p.minus), (q.mode, q.plus, q.minus), a)
        self.assertEqual(self.c.policies["tibia_T1_left"].ctrl_range, (-1.0, 1.0))
        self.assertEqual(pos.policies["tibia_T1_left"].ctrl_range, (-1.35, 1.3))


if __name__ == "__main__":
    unittest.main()
