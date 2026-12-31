"""
The flybody body behind the Body contract: it loads, its joints() are what
the coupling needs, it steps 100 ms without a MuJoCo warning, state() has
every field the runner and the proprioceptor read, render() returns an
image, and force mode is force mode (a torque pulse moves the joint).

Skipped as a whole when the flybody XML cannot be found (no flybody in
this interpreter and no .venv312). Rendering skips on its own when there
is no GL context. No brain is loaded here; the model is loaded once per
class.
"""
import unittest

import numpy as np

try:
    import mujoco  # noqa: F401
    from body import model as bm
    from body.mujoco_body import MujocoBody, make
    from body.coupling import normalise_joint, JOINT_TYPES, DOFS
    from body import openloop
    _IMPORT_ERROR = None
except ImportError as e:  # pragma: no cover
    _IMPORT_ERROR = e

CONTRACT_KEYS = ("joint_angles", "joint_velocities", "contacts", "body_height", "body_pitch", "body_roll",
                 "xy_position", "forward_velocity")
LEG_KEYS = ("T1L", "T1R", "T2L", "T2R", "T3L", "T3R")


def _load(mode="force", **kw):
    if _IMPORT_ERROR is not None:
        raise unittest.SkipTest(f"body modules not importable: {_IMPORT_ERROR}")
    try:
        return MujocoBody(mode=mode, **kw)
    except ImportError as e:
        raise unittest.SkipTest(f"flybody model not available: {e}")


class Force(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = _load("force")

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "body", None) is not None:
            cls.body.close()

    def setUp(self):
        self.body.reset()


class TestLoads(Force):
    def test_loads_and_stands_on_its_keyframe(self):
        s = self.body.state()
        self.assertAlmostEqual(s["body_height"], 0.132, places=3)   # thorax 0.132 cm above the plane (NOTES.md)
        self.assertAlmostEqual(s["body_pitch"], 0.0, places=6)
        self.assertAlmostEqual(s["body_roll"], 0.0, places=6)
        self.assertEqual(s["time_s"], 0.0)
        self.assertEqual(self.body.timestep_s, 1e-4)

    def test_make_is_the_runners_entry_point(self):
        b = make()
        try:
            self.assertIsInstance(b, MujocoBody)
            self.assertEqual(b.mode, "force")
        finally:
            b.close()

    def test_bad_mode_is_refused(self):
        with self.assertRaises(ValueError):
            MujocoBody(mode="torque")


class TestJoints(Force):
    def test_fifty_four_entries_forty_eight_leg_plus_six_adhesion(self):
        js = self.body.joints()
        self.assertEqual(len(js), 54)
        self.assertEqual(sum(j["dof"] == "adhesion" for j in js), 6)
        self.assertEqual(sum(j["dof"] == "tendon" for j in js), 6)
        for L in ("T1", "T2", "T3"):
            for S in ("L", "R"):
                self.assertEqual(sum(1 for j in js if j["leg"] == L and j["side"] == S), 9, (L, S))

    def test_every_entry_passes_the_couplings_normaliser(self):
        names = set()
        for j in self.body.joints():
            d = normalise_joint(j)
            self.assertIn(d["joint_type"], JOINT_TYPES)
            self.assertIn(d["dof"], DOFS)
            self.assertFalse(d["rest_clipped"], j["actuator"])
            names.add(j["actuator"])
        self.assertEqual(len(names), 54, "actuator names must be unique")

    def test_force_mode_ranges_and_rest(self):
        for j in self.body.joints():
            if j["dof"] == "adhesion":
                self.assertEqual(j["ctrl_range"], [0.0, 1.0])
            else:
                self.assertEqual(j["ctrl_range"], [-1.0, 1.0], j["actuator"])
            self.assertEqual(j["rest"], 0.0)
            self.assertIn(j["gain"], (0.8, 0.4, 0.985), j["actuator"])
        m = self.body.model
        for i in self.body._leg_act:
            np.testing.assert_array_equal(m.actuator_biasprm[i, :3], 0.0)

    def test_joints_agree_with_the_inventory_json(self):
        from body.coupling import joints_from_actuators_json, ACTUATORS_JSON
        if not ACTUATORS_JSON.exists():
            self.skipTest("body/actuators.json absent")
        live = {j["actuator"]: j for j in self.body.joints()}
        for a in joints_from_actuators_json(mode="force"):
            self.assertIn(a["actuator"], live)
            for k in ("name", "ctrl_range", "leg", "side", "joint_type", "dof", "rest", "gain"):
                self.assertEqual(live[a["actuator"]][k], a[k], (a["actuator"], k))
            if a["axis"] is not None:
                np.testing.assert_allclose(live[a["actuator"]]["axis"], a["axis"])

    def test_ranges_are_the_joint_ranges(self):
        m = self.body.model
        for j in self.body.joints():
            if j["dof"] in ("adhesion", "tendon"):
                continue
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j["name"])
            self.assertEqual(j["range"], [float(x) for x in m.jnt_range[jid]])
            self.assertLess(j["range"][0], j["range"][1])


class TestStep(Force):
    def test_steps_100ms_without_warning(self):
        for _ in range(10):
            self.body.step(0.010)
        s = self.body.state()
        self.assertAlmostEqual(s["time_s"], 0.100, places=9)
        self.assertEqual(s["warnings"], 0)
        for v in s["joint_angles"].values():
            self.assertTrue(np.isfinite(v))

    def test_dt_must_be_a_multiple_of_the_timestep(self):
        with self.assertRaises(ValueError):
            self.body.step(0.00015)
        with self.assertRaises(ValueError):
            self.body.step(0.0)

    def test_set_ctrl_unknown_name_raises_and_range_is_clipped(self):
        with self.assertRaises(KeyError):
            self.body.set_ctrl({"tibia_T9_left": 0.1})
        self.body.set_ctrl({"tibia_T1_left": 7.0, "adhere_claw_T1_left": -3.0})
        self.assertEqual(float(self.body.data.ctrl[self.body._act_index["tibia_T1_left"]]), 1.0)
        self.assertEqual(float(self.body.data.ctrl[self.body._act_index["adhere_claw_T1_left"]]), 0.0)
        self.assertEqual(self.body.n_clipped, 2)
        with self.assertRaises(ValueError):
            self.body.set_ctrl({"tibia_T1_left": float("nan")})

    def test_absent_actuators_keep_their_ctrl(self):
        i = self.body._act_index["tibia_T1_left"]
        self.body.set_ctrl({"tibia_T1_left": 0.3})
        self.body.set_ctrl({"femur_T1_left": -0.2})
        self.assertAlmostEqual(float(self.body.data.ctrl[i]), 0.3)

    def test_a_torque_pulse_moves_the_joint(self):
        # force mode: 50 ms of ctrl = +1 on one knee (0.4 dyn*cm) must turn it; NOTES.md's sign experiment
        name = "tibia_T1_left"
        q0 = self.body.state()["joint_angles"][name]
        self.body.set_ctrl({name: 1.0})
        for _ in range(5):
            self.body.step(0.010)
        dq = self.body.state()["joint_angles"][name] - q0
        self.assertGreater(abs(dq), 0.01, dq)

    def test_reset_restores_the_standing_pose(self):
        q0 = np.array(list(self.body.state()["joint_angles"].values()))
        self.body.set_ctrl({"tibia_T1_left": 1.0, "femur_T2_right": -1.0})
        for _ in range(5):
            self.body.step(0.010)
        self.assertGreater(np.abs(np.array(list(self.body.state()["joint_angles"].values())) - q0).max(), 0.01)
        self.body.reset()
        s = self.body.state()
        np.testing.assert_array_equal(np.array(list(s["joint_angles"].values())), q0)
        self.assertEqual(s["time_s"], 0.0)
        self.assertEqual(float(self.body.data.ctrl[self.body._act_index["tibia_T1_left"]]), 0.0)

    def test_two_bodies_step_identically(self):
        other = _load("force")
        try:
            for b in (self.body, other):
                b.set_ctrl({"tibia_T1_left": 0.5, "coxa_T3_right": -0.4})
                for _ in range(3):
                    b.step(0.010)
            np.testing.assert_array_equal(self.body.data.qpos, other.data.qpos)
        finally:
            other.close()


class TestState(Force):
    def test_contract_keys_present_and_finite(self):
        self.body.step(0.010)
        s = self.body.state()
        for k in CONTRACT_KEYS:
            self.assertIn(k, s)
        self.assertEqual(len(s["joint_angles"]), 66)
        self.assertEqual(set(s["joint_angles"]), set(s["joint_velocities"]))
        self.assertEqual(tuple(s["contacts"]), LEG_KEYS)
        self.assertEqual(len(s["xy_position"]), 2)
        for k in ("body_height", "body_pitch", "body_roll", "forward_velocity"):
            self.assertTrue(np.isfinite(s[k]), k)
        for leg in ("T1_left", "T1_right", "T2_left", "T2_right", "T3_left", "T3_right"):
            self.assertIn(f"tibia_{leg}", s["joint_angles"])

    def test_the_runner_reads_this_state(self):
        s = self.body.state()
        names = list(s["joint_angles"])
        row = openloop.state_row(s, names)
        self.assertEqual(row["joint_angles"].shape, (66,))
        self.assertFalse(np.isnan(row["joint_angles"]).any())
        self.assertEqual(row["contacts"].shape, (6,))
        self.assertEqual(row["xy_position"].shape, (2,))
        joints = openloop.s2_joint_per_leg(names)
        self.assertEqual(list(joints.values()),
                         [f"tibia_{leg}" for leg in ("T1_left", "T1_right", "T2_left", "T2_right", "T3_left", "T3_right")])
        for leg in LEG_KEYS:
            self.assertIsNotNone(openloop.leg_key(leg))

    def test_standing_contacts_carry_the_weight(self):
        # position mode: the stock servos hold the pose; after settling the six claw touch
        # forces sum to the fly's weight (MEASURED 0.966 dyn), a check that contacts are forces
        b = _load("position")
        try:
            for _ in range(20):
                b.step(0.010)
            s = b.state()
            total = sum(s["contacts"].values())
            self.assertAlmostEqual(total, b.weight_dyn, delta=0.15 * b.weight_dyn)
            self.assertGreater(s["body_height"], 0.9 * 0.132)
        finally:
            b.close()

    def test_position_mode_rest_is_qpos0_and_ranges_are_joint_ranges(self):
        b = _load("position")
        try:
            for j in b.joints():
                if j["dof"] == "adhesion":
                    continue
                self.assertEqual(j["rest"], 0.0)
                if j["dof"] != "tendon":
                    self.assertEqual(j["ctrl_range"], j["range"], j["actuator"])
        finally:
            b.close()

    def test_describe_is_json_and_discloses_the_mode(self):
        import json
        d = json.loads(json.dumps(self.body.describe()))
        self.assertEqual(d["mode"], "force")
        self.assertEqual(d["substeps_per_10ms"], 100)
        self.assertEqual(d["na_activation_states"], 0)


class TestRender(Force):
    def test_render_returns_an_image_that_changes_with_motion(self):
        try:
            img = self.body.render()
        except Exception as e:  # no GL context here: a fact about the machine, not the body
            self.skipTest(f"offscreen rendering unavailable: {type(e).__name__}: {e}")
        self.assertEqual(img.shape, (480, 640, 3))
        self.assertEqual(img.dtype, np.uint8)
        self.assertGreater(len(np.unique(img[::4, ::4].reshape(-1, 3), axis=0)), 50)
        self.body.set_ctrl({"tibia_T1_left": 1.0, "femur_T1_left": 1.0})
        for _ in range(10):
            self.body.step(0.010)
        img2 = self.body.render("track1")
        self.assertTrue((img != img2).any())
        img3 = self.body.render("side")
        self.assertEqual(img3.shape, (480, 640, 3))


class TestCouplingOnTheLiveBody(Force):
    def test_coupling_map_from_live_joints_matches_the_inventory_map(self):
        from body import coupling as cp
        if not cp.MOTOR_MAP_PATH.exists() or not cp.ACTUATORS_JSON.exists():
            self.skipTest("stage-0 motor map or the body inventory is absent")
        mm = cp.MotorMap.load()
        live = cp.Coupling(mm, self.body.joints())
        json_ = cp.Coupling(mm, cp.joints_from_actuators_json(mode="force"))
        self.assertEqual(cp.to_json(live.to_document()), cp.to_json(json_.to_document()))
        s = live.to_document()["summary"]
        self.assertEqual(s["n_joints"], 54)
        self.assertEqual(s["n_mapped"] + s["n_unmapped"], 54)
        # every ctrl the coupling emits is an actuator this body has
        ctrl = live.step(live.silent(), 0.010)
        self.body.set_ctrl(ctrl)
        self.body.step(0.010)


if __name__ == "__main__":
    unittest.main()
