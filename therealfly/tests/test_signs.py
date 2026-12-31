"""
The sign experiment (body/signs.py): the arithmetic on fakes, and on the
real MuJoCo body the measurements the coupling's signs rest on. The knee
is the joint that matters (S2 scores it, its pools are the high-confidence
ones), so its numbers are pinned: +ctrl raises q, +q opens the knee, and
so the flexor pool carries -1. The last test closes the argument on the
live body: with the measured signs the flexor pool flexes the knee, with
the +1 placeholder it extends it. Live-body checks skip as a whole where
the flybody XML is absent; no brain is loaded here.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from body import signs as sg

try:
    import mujoco  # noqa: F401
    from body.mujoco_body import MujocoBody
    _IMPORT_ERROR = None
except ImportError as e:  # pragma: no cover
    _IMPORT_ERROR = e

LEGS6 = [f"{leg}_{side}" for leg in ("T1", "T2", "T3") for side in ("left", "right")]


def _load():
    if _IMPORT_ERROR is not None:
        raise unittest.SkipTest(f"body modules not importable: {_IMPORT_ERROR}")
    try:
        return MujocoBody(mode="force")
    except ImportError as e:
        raise unittest.SkipTest(f"flybody model not available: {e}")


class TestArithmetic(unittest.TestCase):
    def test_interior_angle(self):
        self.assertAlmostEqual(sg.interior_angle_deg([1, 0, 0], [0, 0, 0], [0, 1, 0]), 90.0)
        self.assertAlmostEqual(sg.interior_angle_deg([1, 0, 0], [0, 0, 0], [-1, 0, 0]), 180.0)
        self.assertAlmostEqual(sg.interior_angle_deg([1, 0, 0], [0, 0, 0], [1, 0, 0]), 0.0)

    def test_monotonic_direction(self):
        self.assertEqual(sg.monotonic_direction([1, 2, 3]), 1)
        self.assertEqual(sg.monotonic_direction([3, 2, 1]), -1)
        self.assertEqual(sg.monotonic_direction([1, 3, 2]), 0)
        self.assertEqual(sg.monotonic_direction([1, 1, 2]), 0)

    def test_combine_sign_is_the_product_and_unknown_is_none(self):
        # the knee: +ctrl raises q, +q opens the knee, the flexor closes it -> -1
        self.assertEqual(sg.combine_sign(1, 1, -1), -1.0)
        # a coxa swing: +ctrl raises q, +q moves the tip forward, the promotor moves it forward -> +1
        self.assertEqual(sg.combine_sign(1, 1, +1), 1.0)
        # a reversed actuator would flip it
        self.assertEqual(sg.combine_sign(-1, 1, -1), 1.0)
        self.assertIsNone(sg.combine_sign(1, 0, -1))
        self.assertIsNone(sg.combine_sign(0, 1, -1))
        self.assertIsNone(sg.combine_sign(1, 1, None))

    def test_rules_cover_every_driven_dof_and_name_the_knee_as_high(self):
        keys = set(sg.RULES)
        for k in (("tibia", "extend"), ("femur", "extend"), ("coxa", "extend"), ("coxa", "abduct"),
                  ("coxa", "twist"), ("femur", "twist"), ("tarsus", "extend")):
            self.assertIn(k, keys)
        self.assertEqual(sg.RULES[("tibia", "extend")]["confidence"], "high")
        self.assertEqual(sg.RULES[("tibia", "extend")]["plus_direction"], -1)
        for k in (("coxa", "abduct"), ("femur", "twist")):
            self.assertIsNone(sg.RULES[k]["plus_direction"])
            self.assertEqual(sg.RULES[k]["confidence"], "none")

    def test_missing_map_raises_with_the_command(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(sg.SignMapMissing) as cm:
                sg.load_signs(Path(d) / "no_such.json")
            self.assertIn("py -m body.signs", str(cm.exception))
            self.assertIn("--placeholder-signs", str(cm.exception))

    def test_load_signs_reads_only_the_measured_block(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sign_map.json"
            p.write_text(json.dumps({"signs": {"tibia_T1_left": -1, "coxa_T1_left": 1},
                                     "placeholders": [{"actuator": "femur_twist_T1_left"}]}), encoding="utf-8")
            s = sg.load_signs(p)
            self.assertEqual(dict(s), {"coxa_T1_left": 1.0, "tibia_T1_left": -1.0})
            self.assertEqual(list(s), ["coxa_T1_left", "tibia_T1_left"])


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = _load()

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "body", None) is not None:
            cls.body.close()

    def setUp(self):
        self.body.reset()


class TestKneeGeometry(Live):
    def test_positive_tibia_angle_opens_the_knee(self):
        # MEASURED and quoted in body/proprioception.py: interior angle ~31 deg at -1 rad, ~146 deg at +1 rad
        fr = sg._Frames(self.body)
        angles = []
        for q in (-1.0, 0.0, 1.0):
            fr.set_joint("tibia_T1_left", q)
            angles.append(fr.proxy("knee_interior_angle_deg", "T1", "left"))
        self.body.reset()
        self.assertAlmostEqual(angles[0], 31.7, delta=1.0)
        self.assertAlmostEqual(angles[1], 88.9, delta=1.0)
        self.assertAlmostEqual(angles[2], 146.1, delta=1.0)
        self.assertEqual(sg.monotonic_direction(angles), 1)

    def test_positive_ctrl_raises_q_on_the_knee_and_the_pulse_is_clean(self):
        entry = next(j for j in self.body.joints() if j["actuator"] == "tibia_T1_left")
        plus = sg.pulse(self.body, entry, +1.0)
        minus = sg.pulse(self.body, entry, -1.0)
        self.assertGreater(plus, 1.0, plus)      # to the extension limit within 50 ms (measured +1.32 rad)
        self.assertLess(minus, -1.0, minus)
        self.assertEqual(self.body.state()["time_s"], 0.0)   # pulse() leaves the body reset

    def test_positive_femur_angle_opens_the_coxa_femur_angle_and_lowers_the_tip(self):
        fr = sg._Frames(self.body)
        entry = next(j for j in self.body.joints() if j["actuator"] == "femur_T1_left")
        lo, hi = entry["range"]
        ang, z = [], []
        for q in (lo, 0.0, hi):
            fr.set_joint("femur_T1_left", q)
            ang.append(fr.proxy("coxa_femur_interior_angle_deg", "T1", "left"))
            z.append(fr.proxy("tip_z_cm", "T1", "left"))
        self.body.reset()
        self.assertEqual(sg.monotonic_direction(ang), 1)
        self.assertEqual(sg.monotonic_direction(z), -1)

    def test_positive_tarsus_angle_raises_the_tip(self):
        fr = sg._Frames(self.body)
        for leg in LEGS6:
            L, S = leg.split("_")
            entry = next(j for j in self.body.joints() if j["actuator"] == f"tarsus_{leg}")
            lo, hi = entry["range"]
            z = []
            for q in (lo, 0.0, hi):
                fr.set_joint(f"tarsus_{leg}", q)
                z.append(fr.proxy("tip_z_cm", L, S))
            self.assertEqual(sg.monotonic_direction(z), 1, (leg, z))
        self.body.reset()


class TestSignMap(Live):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.doc = sg.measure_signs(cls.body)

    def test_every_actuator_is_measured_and_every_pulse_is_clean(self):
        s = self.doc["summary"]
        self.assertEqual(self.doc["provenance"]["n_actuators"], 54)
        self.assertEqual(s["n_pulsed"], 48)                 # 42 joint + 6 tendon actuators; adhesion is not pulsed
        self.assertEqual(s["n_pulse_clean"], 48)
        self.assertEqual(s["n_by_construction"], 6)
        self.assertEqual(s["n_unmapped"], 6)
        self.assertEqual(s["n_measured"] + s["n_placeholder"], 42)

    def test_the_knee_femur_and_tarsus_carry_minus_one_on_every_leg(self):
        signs = self.doc["signs"]
        for leg in LEGS6:
            self.assertEqual(signs[f"tibia_{leg}"], -1.0, leg)
            self.assertEqual(signs[f"femur_{leg}"], -1.0, leg)
            self.assertEqual(signs[f"tarsus_{leg}"], -1.0, leg)
        by = self.doc["summary"]["signs_by_segment_dof"]
        self.assertEqual(by["tibia/extend"], [-1.0])
        self.assertEqual(by["femur/extend"], [-1.0])
        self.assertEqual(by["tarsus/extend"], [-1.0])
        self.assertEqual(by["coxa/twist"], [1.0])

    def test_unassignable_dofs_are_placeholders_with_reasons(self):
        ph = {p["actuator"]: p["reason"] for p in self.doc["placeholders"]}
        for leg in LEGS6:
            self.assertIn(f"coxa_abduct_{leg}", ph)
            self.assertIn(f"femur_twist_{leg}", ph)
            self.assertNotIn(f"coxa_abduct_{leg}", self.doc["signs"])
        for a, why in ph.items():
            self.assertTrue(why, a)
        rows = {r["actuator"]: r for r in self.doc["actuators"]}
        # the measurement is kept even where no sign is assigned
        self.assertEqual(len(rows["coxa_abduct_T1_left"]["proxy_values"]), 3)
        self.assertEqual(rows["tibia_T1_left"]["source"], "measured")
        self.assertEqual(rows["tibia_T1_left"]["confidence"], "high")
        self.assertEqual(rows["tarsus2_T1_left"]["source"], "unmapped")
        self.assertEqual(rows["adhere_claw_T1_left"]["source"], "by construction")

    def test_written_map_has_no_clock_and_round_trips(self):
        text = sg.to_json(self.doc)
        for word in ("timestamp", "date", "written_at", "2026"):
            self.assertNotIn(word, text.lower())
        with tempfile.TemporaryDirectory() as d:
            p = sg.write_sign_map(self.doc, Path(d) / "sign_map.json")
            self.assertEqual(sg.load_signs(p), sg.load_signs(p))
            self.assertEqual(dict(sg.load_signs(p)), {k: float(v) for k, v in self.doc["signs"].items()})
            doc2 = sg.measure_signs(self.body)
            self.assertEqual(sg.to_json(doc2), text)      # deterministic: same body, same bytes

    def test_the_committed_map_matches_this_body(self):
        if not sg.SIGN_MAP_PATH.exists():
            self.skipTest("build/sign_map.json not written yet (py -m body.signs)")
        self.assertEqual(dict(sg.load_signs()), {k: float(v) for k, v in self.doc["signs"].items()})


class TestCouplingOnTheLiveBody(Live):
    """The flexor pool must flex the knee; that is what the sign is for."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from body import coupling as cp
        if not cp.MOTOR_MAP_PATH.exists():
            raise unittest.SkipTest("stage-0 motor map absent")
        cls.cp = cp
        cls.mm = cp.MotorMap.load()
        cls.signs = sg.measure_signs(cls.body)["signs"]

    def knee_after(self, signs, flexor_hz, extensor_hz, steps=10):
        c = self.cp.Coupling(self.mm, self.body.joints(), signs=signs)
        pol = c.policies["tibia_T1_left"]
        self.assertEqual(pol.mode, "paired")
        hz = c.silent()
        hz[pol.plus.key] = flexor_hz
        hz[pol.minus.key] = extensor_hz
        self.body.reset()
        q0 = self.body.state()["joint_angles"]["tibia_T1_left"]
        for _ in range(steps):
            self.body.set_ctrl(c.step(hz, 0.010))
            self.body.step(0.010)
        q1 = self.body.state()["joint_angles"]["tibia_T1_left"]
        self.body.reset()
        return q1 - q0

    def test_flexor_activity_flexes_the_knee_with_measured_signs_and_extends_it_on_the_placeholder(self):
        dq_measured = self.knee_after(self.signs, flexor_hz=300.0, extensor_hz=0.0)
        dq_placeholder = self.knee_after({}, flexor_hz=300.0, extensor_hz=0.0)
        self.assertLess(dq_measured, -0.1, dq_measured)        # +q opens the knee, so flexion is -q
        self.assertGreater(dq_placeholder, 0.1, dq_placeholder)

    def test_extensor_activity_extends_the_knee_with_measured_signs(self):
        # the smoke's situation: the extensor pool dominant (163 vs 32 Hz on T1 left)
        dq = self.knee_after(self.signs, flexor_hz=32.0, extensor_hz=163.0)
        self.assertGreater(dq, 0.05, dq)

    def test_the_coupling_map_records_the_sign_and_its_source(self):
        c = self.cp.Coupling(self.mm, self.body.joints(), signs=self.signs, signs_source="test")
        doc = c.to_document()
        tib = [j for j in doc["joints"] if j["actuator"] == "tibia_T1_left"][0]
        self.assertEqual((tib["sign"], tib["sign_source"]), (-1.0, "measured"))
        self.assertEqual(doc["constants"]["signs_source"], "test")
        self.assertEqual(len(doc["constants"]["signs_overridden"]), len(self.signs))
        for a in doc["constants"]["signs_unmeasured"]:
            self.assertTrue(a.startswith(("coxa_abduct_", "femur_twist_", "coxa_T3_", "adhere_claw_")), a)


if __name__ == "__main__":
    unittest.main()
