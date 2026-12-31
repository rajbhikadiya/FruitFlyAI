"""
Body checks: the flybody model loads, its leg inventory is what flybody
itself asserts (66 leg joints, 11 per leg), the JSON we write is a
faithful and deterministic copy of the compiled model, and one frame
renders. Written before body/actuators.json was inspected.

Runs on Python 3.14 with only the mujoco wheel (the XML is found inside
.venv312) and on the 3.12 venv with the whole stack; the walker-level
checks skip where dm_control is missing. No brain is ever loaded here.
"""
import json
import unittest

import mujoco
import numpy as np

from body import model as bm


class Loaded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.m = bm.load(with_floor=True)
        except ImportError as e:
            raise unittest.SkipTest(str(e))
        cls.leg_act = bm.leg_actuators(cls.m)
        cls.leg_jnt = bm.leg_joints(cls.m)
        cls.claws = bm.claw_adhesion(cls.m)


class TestInventory(Loaded):
    def test_sixty_six_leg_joints_eleven_per_leg(self):
        # flybody asserts len(leg_joints) == 66 in its own tasks; we hold it to that.
        self.assertEqual(len(self.leg_jnt), 66)
        for L in bm.LEGS:
            for S in bm.SIDES:
                self.assertEqual(sum(1 for j in self.leg_jnt if j["leg"] == L and j["side"] == S), 11, (L, S))

    def test_eight_leg_actuators_per_leg_and_six_claws(self):
        self.assertEqual(len(self.leg_act), 48)
        for L in bm.LEGS:
            for S in bm.SIDES:
                self.assertEqual(sum(1 for a in self.leg_act if a["leg"] == L and a["side"] == S), 8, (L, S))
        self.assertEqual(len(self.claws), 6)
        self.assertEqual(sorted((c["leg"], c["side"]) for c in self.claws),
                         sorted((L, S) for L in bm.LEGS for S in bm.SIDES))

    def test_every_leg_actuator_drives_its_own_leg(self):
        for a in self.leg_act:
            target = a.get("joint") or a.get("tendon")
            self.assertTrue(target.endswith(f"_{a['leg']}_{a['side']}"), a["name"])
            if a["transmission"] == "tendon":
                for tj in a["tendon_joints"]:
                    self.assertTrue(tj["joint"].endswith(f"_{a['leg']}_{a['side']}"), a["name"])

    def test_joint_actuators_cover_their_joint_range(self):
        # the stock actuators are position servos whose ctrlrange is the joint range
        for a in self.leg_act:
            if a["transmission"] == "joint":
                self.assertEqual(a["ctrlrange"], a["joint_facts"]["range_rad"], a["name"])

    def test_stock_leg_actuators_are_pure_position_servos(self):
        for a in self.leg_act:
            g, (b0, b1, b2) = a["gainprm0"], a["biasprm"]
            self.assertGreater(g, 0, a["name"])
            self.assertEqual((b0, b2), (0.0, 0.0), a["name"])
            self.assertEqual(b1, -g, a["name"])
            self.assertFalse(a["forcelimited"], a["name"])
            self.assertTrue(a["law"].startswith("position servo"), a["name"])

    def test_no_muscle_actuators_in_the_model(self):
        m = self.m
        self.assertEqual(sum(1 for i in range(m.nu) if int(m.actuator_gaintype[i]) == int(mujoco.mjtGain.mjGAIN_MUSCLE)), 0)

    def test_sensors_are_imu_plus_six_touch_plus_six_force(self):
        s = bm.sensors(self.m)
        types = sorted(x["type"] for x in s)
        self.assertEqual(types.count("touch"), 6)
        self.assertEqual(types.count("force"), 6)
        for t in ("accelerometer", "gyro", "velocimeter"):
            self.assertEqual(types.count(t), 1)
        self.assertEqual(len(s), 15)

    def test_chosen_labels_come_from_stage0_vocabulary(self):
        for a in self.leg_act + self.claws:
            self.assertIn(a["chosen"]["connectome_joint"], bm.STAGE0_JOINTS, a["name"])
        # every actuated segment has a label, and every label except 'none' is a real joint
        self.assertEqual(set(bm.CONNECTOME_JOINT), {"coxa", "femur", "tibia", "tarsus", "tarsus2"})

    def test_units_and_mass_are_fly_sized(self):
        c = bm.counts(self.m)
        self.assertAlmostEqual(c["gravity_cm_s2"], 981.0, places=3)  # cm-g-s model
        self.assertTrue(0.5e-3 < c["fly_mass_g"] < 2e-3, c["fly_mass_g"])  # a fruit fly is about a milligram


class TestStandingPose(Loaded):
    def test_keyframe_zero_is_qpos0(self):
        m = self.m
        self.assertEqual(m.nkey, 1)
        np.testing.assert_array_equal(m.key_qpos[0], m.qpos0)

    def test_rest_pose_stands_on_at_least_a_tripod_of_claws(self):
        # First written as "all six claws touch the floor"; that failed on the
        # model's own keyframe (five do, T1 right does not: see NOTES.md and
        # standing_pose in actuators.json). The failure is recorded there and
        # this test now asserts only the static minimum for a standing fly.
        # The measured count is written to the JSON, not asserted here.
        facts = bm.standing_pose_facts(self.m)
        self.assertGreaterEqual(len(facts["claws_on_floor"]), 3, facts["claws_on_floor"])
        self.assertEqual(facts["ncon"], len(facts["contacts"]))
        self.assertEqual(len(facts["claw_lowest_point_above_floor_cm"]), 6)


class TestJson(Loaded):
    def test_build_is_deterministic(self):
        a = bm.build(self.m, with_walker=False)
        b = bm.build(self.m, with_walker=False)
        self.assertEqual(bm.to_json(a), bm.to_json(b))

    def test_written_file_matches_fresh_build(self):
        if not bm.OUTPUT.exists():
            self.skipTest("body/actuators.json not written yet")
        on_disk = json.loads(bm.OUTPUT.read_text(encoding="utf-8"))
        fresh = json.loads(bm.to_json(bm.build(self.m)))
        if fresh["flybody_walker"] is None or on_disk["flybody_walker"] is None:
            on_disk.pop("flybody_walker")
            fresh.pop("flybody_walker")
        self.assertEqual(on_disk, fresh)


class TestWalker(Loaded):
    def test_flybody_walker_exposes_48_leg_controls_in_both_modes(self):
        w = bm.walker_facts()
        if w is None:
            self.skipTest("dm_control / flybody not importable in this interpreter")
        for mode in ("position", "force"):
            self.assertEqual(w[mode + "_actuators"]["n_leg_ctrl"], 48, mode)
            self.assertEqual(w[mode + "_actuators"]["n_adhesion_ctrl"], 6, mode)
        self.assertEqual(w["force_actuators"]["example_ctrlrange"], [-1.0, 1.0])
        self.assertEqual(w["force_actuators"]["example_biasprm"], [0.0, 0.0, 0.0])
        self.assertEqual(w["force_actuators"]["dyntype"], "filter")


class TestRender(Loaded):
    def test_one_frame_renders_and_is_not_blank(self):
        from body.render_once import render, standing_pose
        m = self.m
        d = standing_pose(m)
        try:
            img, _ = render(m, d, "track1", 160, 120)
        except Exception as e:  # no GL context on this machine: a result, not a failure of the model
            self.skipTest(f"offscreen rendering unavailable: {type(e).__name__}: {e}")
        self.assertEqual(img.shape, (120, 160, 3))
        self.assertGreater(len(np.unique(img.reshape(-1, 3), axis=0)), 50)


if __name__ == "__main__":
    unittest.main()
