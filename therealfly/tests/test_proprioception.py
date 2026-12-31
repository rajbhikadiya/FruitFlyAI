"""
Stage 3 sensory checks, written from the task's rules before the real map
was inspected: the three encodings are monotone in what they encode and
zero contact gives zero campaniform rate; every neuron lands in at most
one group and the drive dict has no overlapping index sets; every body
joint is either mapped to a non-empty group or listed as unmapped with a
reason; the document is a deterministic function of its inputs.

Most classes run on a fake annotation table (a few dozen rows that
exercise every branch: synonym labels, type-code propagation, a
conflicting code, wildcards, thoracic nerves, a missing side) and a fake
body state. The last class reads the real 14 MB annotation file once and
never loads a brain.
"""
import json
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from body import proprioception as pp

LEGS, SIDES = ("T1", "T2", "T3"), ("left", "right")
JOINT_NAMES = ("coxa_abduct", "coxa_twist", "coxa", "femur_twist", "femur", "tibia",
               "tarsus", "tarsus2", "tarsus3", "tarsus4", "tarsus5")


def fake_joints():
    """The 66 leg joint names of the body with made-up (but increasing) ranges."""
    out = []
    for L in LEGS:
        for S in SIDES:
            for j in JOINT_NAMES:
                out.append({"name": f"{j}_{L}_{S}", "ctrl_range": [-1.0, 1.0], "axis": [1, 0, 0],
                            "leg": L, "joint_type": "hinge"})
    return out


def fake_ranges():
    return {j["name"]: [-1.35, 1.3] if j["name"].startswith("tibia") else [-0.2, 1.7] for j in fake_joints()}


def fake_annotations():
    """Rows: (superclass, class, subclass, type, synonyms, entryNerve, rootSide)."""
    rows = []
    P, T, G = "mechanosensory_proprioceptive", "mechanosensory_tactile", "gustatory"
    cho, cam, hp = "chordotonal organ", "campaniform sensilla", "hair plate"
    # synonym-labelled FeCO cells, all on the right hind leg as in the data
    rows += [("vnc_sensory", P, cho, "SNpp50", "FeCO claw", "MetaLN", "R")] * 3
    rows += [("vnc_sensory", P, cho, "SNpp40", "FeCO club", "MetaLN", "R")] * 2
    rows += [("vnc_sensory", P, cho, "SNpp41", "FeCO hook", "MetaLN", "R")] * 2
    # one code labelled two ways: every cell of it must come out ambiguous
    rows += [("vnc_sensory", P, cho, "SNpp99", "FeCO claw", "MetaLN", "R"),
             ("vnc_sensory", P, cho, "SNpp99", "FeCO club", "MetaLN", "R"),
             ("vnc_sensory", P, cho, "SNpp99", None, "MesoLN", "L")]
    # the same codes elsewhere, unlabelled: sub-population by type code
    for nerve, side in (("MesoLN", "L"), ("MesoLN", "R"), ("ProLN", "L"), ("ProLN", "R")):
        rows += [("vnc_sensory", P, cho, "SNpp50", None, nerve, side)] * 2
        rows += [("vnc_sensory", P, cho, "SNpp40", None, nerve, side)]
        rows += [("vnc_sensory", P, cho, "SNpp41", None, nerve, side)]
    rows += [("vnc_sensory", P, cho, "SNpp41", None, "MetaLN", "L")] * 2      # T3 left: hook only
    rows += [("vnc_sensory", P, cho, "SNpp42", None, "MesoLN", "L")]          # unlabelled code
    rows += [("vnc_sensory", P, cho, None, None, "MetaLN", "L")]              # untyped
    rows += [("vnc_sensory", P, cho, "SNpp17", "MNC, Gorko Nature 2024", "ProCN", "L")]   # thoracic nerve
    # hair plates: none on the left hind leg on purpose
    for nerve, side in (("MesoLN", "L"), ("MesoLN", "R"), ("MetaLN", "R"), ("VProN", "L"), ("DProN", "R")):
        rows += [("vnc_sensory", P, hp, "SNpp45", None, nerve, side)]
    rows += [("vnc_sensory", P, "leg", "SNpp45", None, "MesoLN", "L")]        # organ by type code
    rows += [("vnc_sensory", P, "leg", "SNppxx", "hair plate", "MetaLN", "R")]  # organ by synonym
    rows += [("vnc_sensory", P, hp, "SNpp19", None, "PrN", "L")]              # neck
    # campaniform sensilla on every leg nerve, plus a haltere field and a side-less cell
    for nerve in ("ProLN", "MesoLN", "MetaLN"):
        for side in ("L", "R"):
            rows += [("vnc_sensory", P, cam, "SNpp53", None, nerve, side)]
    rows += [("vnc_sensory", P, cam, "SApp08", None, "DMetaN", "L")]
    rows += [("vnc_sensory", P, cam, "SNpp53", None, "MesoLN", None)]
    # leg proprioceptors with no organ
    rows += [("vnc_sensory", P, "leg", "SNppxx", None, "MesoLN", "L"),
             ("vnc_sensory", P, "leg", "SNpp77", None, "MesoLN", "R"),
             ("sensory_ascending", P, "abdomen", "SNpp02", None, "AbN3", "L")]
    # bristles and non-sensory rows
    rows += [("vnc_sensory", T, "mechanosensory bristle", "SNta01", None, "ProLN", "L")] * 2
    rows += [("vnc_sensory", T, "leg", "SNta02", None, "MesoLN", "R"),
             ("vnc_sensory", T, "mechanosensory bristle", "SNta03", None, "ADMN", "L"),
             ("vnc_sensory", G, "leg bristle", "SNta04", None, "MetaLN", "L"),
             ("vnc_motor", None, "fl", "Ti flexor MN", None, None, "L"),
             ("cb_intrinsic", None, None, "KCab", None, None, "R")]
    df = pd.DataFrame(rows, columns=["superclass", "class", "subclass", "type", "synonyms", "entryNerve", "rootSide"])
    df.insert(0, "bodyId", np.arange(1000, 1000 + len(df), dtype=np.int64))
    df["somaNeuromere"] = None
    df["somaSide"] = None
    return df


def fake_graph(ann):
    bodies = np.sort(np.concatenate([ann["bodyId"].to_numpy(), np.array([1, 2, 3, 5000], dtype=np.int64)]))
    sc = np.array(["cb_intrinsic"] * len(bodies), dtype=object)
    by = ann.set_index("bodyId")["superclass"]
    for i, b in enumerate(bodies):
        if b in by.index:
            sc[i] = by.loc[b]
    return {"bodies": bodies, "superclass": sc.astype(str)}


def fake_state(angle=0.0, velocity=0.0, contact=0.0):
    angles = {j["name"]: 0.0 for j in fake_joints()}
    vels = {j["name"]: 0.0 for j in fake_joints()}
    angles["tibia_T1_left"] = angle
    vels["tibia_T1_left"] = velocity
    contacts = {f"{L}_{S}": 0.0 for L in LEGS for S in SIDES}
    contacts["T1_left"] = contact
    return {"joint_angles": angles, "joint_velocities": vels, "contacts": contacts,
            "body_height": 0.132, "body_pitch": 0.0, "body_roll": 0.0, "xy_position": [0.0, 0.0], "forward_velocity": 0.0}


class Fake(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ann = fake_annotations()
        cls.graph = fake_graph(cls.ann)
        cls.neurons = pp.resolve_neurons(cls.ann, cls.graph["bodies"])
        cls.groups = pp.build_groups(cls.neurons)
        cls.joints = fake_joints()
        cls.ranges = fake_ranges()
        cls.prop = pp.Proprioception(cls.groups, cls.joints, cls.ranges)
        cls.by_key = {g.key: g for g in cls.groups}

    def rows(self, **kw):
        m = np.ones(len(self.neurons), dtype=bool)
        for k, v in kw.items():
            col = self.neurons[k]
            m &= np.array([(x == v) if v is not None else (x is None) for x in col])
        return self.neurons.loc[m]


class TestEncoding(unittest.TestCase):
    def test_position_rate_is_monotone_and_bounded(self):
        c = pp.CONSTANTS
        lo, hi = -1.35, 1.3
        angles = np.linspace(lo - 1.0, hi + 1.0, 201)
        r = pp.position_rate(angles, lo, hi)
        self.assertTrue(np.all(np.diff(r) >= 0.0))
        inside = (angles > lo) & (angles < hi)
        self.assertTrue(np.all(np.diff(r[inside]) > 0.0))
        self.assertAlmostEqual(float(pp.position_rate(lo, lo, hi)), c.position_base_hz)
        self.assertAlmostEqual(float(pp.position_rate(hi, lo, hi)), c.rate_max_hz)
        self.assertAlmostEqual(float(pp.position_rate(lo - 5, lo, hi)), c.position_base_hz)
        self.assertAlmostEqual(float(pp.position_rate(hi + 5, lo, hi)), c.rate_max_hz)
        self.assertTrue(np.all(r >= 0.0) and np.all(r <= c.rate_max_hz))
        with self.assertRaises(ValueError):
            pp.position_rate(0.0, 1.0, 1.0)

    def test_velocity_rate_is_monotone_zero_at_rest_and_saturates(self):
        c = pp.CONSTANTS
        self.assertEqual(float(pp.velocity_rate(0.0)), 0.0)
        speeds = np.linspace(0.0, 3 * c.velocity_saturation_rad_s, 301)
        r = pp.velocity_rate(speeds)
        self.assertTrue(np.all(np.diff(r) >= 0.0))
        self.assertTrue(np.all(np.diff(r[speeds < c.velocity_saturation_rad_s]) > 0.0))
        self.assertAlmostEqual(float(pp.velocity_rate(c.velocity_saturation_rad_s)), c.rate_max_hz)
        self.assertAlmostEqual(float(pp.velocity_rate(10 * c.velocity_saturation_rad_s)), c.rate_max_hz)
        np.testing.assert_allclose(pp.velocity_rate(-speeds), r)          # unsigned by default
        self.assertEqual(float(pp.velocity_rate(-5.0, direction=+1)), 0.0)
        self.assertEqual(float(pp.velocity_rate(5.0, direction=-1)), 0.0)
        self.assertGreater(float(pp.velocity_rate(5.0, direction=+1)), 0.0)
        self.assertGreater(float(pp.velocity_rate(-5.0, direction=-1)), 0.0)

    def test_campaniform_rate_zero_without_contact_and_monotone_in_force(self):
        c = pp.CONSTANTS
        for nothing in (0.0, 0, False, None, {}, {"force": 0.0}, np.zeros(3), -1.0, float("nan")):
            self.assertEqual(pp.campaniform_rate(nothing), 0.0, nothing)
        forces = np.linspace(0.0, 2 * c.contact_saturation_dyn, 101)
        r = np.array([pp.campaniform_rate(f) for f in forces])
        self.assertTrue(np.all(np.diff(r) >= 0.0))
        self.assertTrue(np.all(np.diff(r[forces < c.contact_saturation_dyn]) > 0.0))
        self.assertAlmostEqual(pp.campaniform_rate(c.contact_saturation_dyn), c.rate_max_hz)
        self.assertAlmostEqual(pp.campaniform_rate(5 * c.contact_saturation_dyn), c.rate_max_hz)
        self.assertAlmostEqual(pp.campaniform_rate(True), c.rate_max_hz * c.contact_flag_load)
        self.assertAlmostEqual(pp.campaniform_rate(np.array([0.0, 0.0, 0.3])), pp.campaniform_rate(0.3))
        self.assertAlmostEqual(pp.campaniform_rate({"force": 0.3}), pp.campaniform_rate(0.3))

    def test_constants_live_in_one_place(self):
        c = pp.CONSTANTS
        self.assertEqual(c.rate_max_hz, 200.0)
        self.assertLess(c.position_base_hz, c.rate_max_hz)
        self.assertGreater(c.velocity_saturation_rad_s, 0.0)
        self.assertGreater(c.contact_saturation_dyn, 0.0)
        self.assertTrue(0.0 < c.contact_flag_load <= 1.0)
        other = pp.Constants(rate_max_hz=100.0)
        self.assertAlmostEqual(float(pp.position_rate(1.0, 0.0, 1.0, other)), 100.0)


class TestResolution(Fake):
    def test_synonym_labels_and_type_code_propagation(self):
        lab = self.rows(type="SNpp50", entryNerve="MetaLN")
        self.assertEqual(set(lab["subpop"]), {"claw"})
        self.assertEqual(set(lab["subpop_basis"]), {"synonym"})
        prop = self.rows(type="SNpp50", entryNerve="MesoLN")
        self.assertEqual(set(prop["subpop"]), {"claw"})
        self.assertEqual(set(prop["subpop_basis"]), {"type_code"})
        self.assertEqual(set(self.rows(type="SNpp40")["subpop"]), {"club"})
        self.assertEqual(set(self.rows(type="SNpp41")["subpop"]), {"hook"})
        self.assertEqual(set(self.rows(type="SNpp41")["direction"]), {0})   # no flexion/extension label anywhere

    def test_conflicting_code_blocks_propagation_but_not_the_labelled_cells(self):
        """A per-cell synonym is a measurement of that cell and stands; a code seen with two labels carries nothing."""
        q = self.rows(type="SNpp99")
        self.assertEqual(len(q), 3)
        labelled = q.loc[[s is not None for s in q["synonyms"]]]
        self.assertEqual(set(labelled["status"]), {"driven"})
        self.assertEqual(set(labelled["subpop_basis"]), {"synonym"})
        self.assertEqual(sorted(labelled["subpop"]), ["claw", "club"])
        unlabelled = q.loc[[s is None for s in q["synonyms"]]]
        self.assertEqual(list(unlabelled["status"]), ["ambiguous"])
        self.assertEqual(list(unlabelled["subpop"]), ["ambiguous"])
        for g in self.groups:
            self.assertFalse(set(unlabelled["index"]).intersection(g.indices.tolist()))

    def test_unlabelled_wildcard_and_untyped_are_not_driven(self):
        self.assertEqual(set(self.rows(type="SNpp42")["status"]), {"not_driven"})
        self.assertEqual(set(self.rows(type=None, subclass="chordotonal organ")["status"]), {"not_driven"})
        self.assertEqual(set(self.rows(type="SNppxx", subclass="leg", synonyms=None)["status"]), {"not_driven"})
        self.assertEqual(set(self.rows(type="SNpp77")["status"]), {"not_driven"})
        self.assertEqual(set(self.rows(type="SNpp77")["organ"]), {None})

    def test_thoracic_nerves_and_missing_side_are_not_driven(self):
        for nerve in ("ProCN", "PrN", "DMetaN", "AbN3"):
            q = self.rows(entryNerve=nerve)
            self.assertGreater(len(q), 0, nerve)
            self.assertEqual(set(q["status"]), {"not_driven"}, nerve)
            self.assertEqual(set(q["leg"]), {None}, nerve)
        q = self.rows(rootSide=None)
        self.assertEqual(len(q), 1)
        self.assertEqual(list(q["status"]), ["not_driven"])
        self.assertIn("rootSide", q["reason"].iloc[0])

    def test_organ_reaches_leg_subclass_by_type_code_and_by_synonym(self):
        q = self.rows(subclass="leg", type="SNpp45")
        self.assertEqual(list(q["organ"]), ["hair_plate"])
        self.assertEqual(list(q["organ_basis"]), ["type_code"])
        self.assertEqual(list(q["status"]), ["driven"])
        q = self.rows(subclass="leg", synonyms="hair plate")
        self.assertEqual(list(q["organ"]), ["hair_plate"])
        self.assertEqual(list(q["organ_basis"]), ["synonym"])

    def test_only_proprioceptors_are_resolved(self):
        self.assertEqual(len(self.neurons), int((self.ann["class"] == pp.PROPRIOCEPTIVE_CLASS).sum()))
        bodies = self.graph["bodies"]
        for r in self.neurons.itertuples(index=False):
            self.assertEqual(int(bodies[r.index]), int(r.bodyId))
        self.assertTrue(np.all(np.diff(self.neurons["index"].to_numpy()) > 0))

    def test_groups_are_disjoint_sorted_and_cover_exactly_the_driven_cells(self):
        allidx = np.concatenate([g.indices for g in self.groups])
        self.assertEqual(len(allidx), len(np.unique(allidx)))
        driven = set(self.neurons.loc[self.neurons["status"] == "driven", "index"].tolist())
        self.assertEqual(set(allidx.tolist()), driven)
        for g in self.groups:
            self.assertGreater(len(g.indices), 0, g.key)
            self.assertTrue(np.all(np.diff(g.indices) > 0), g.key)
            self.assertEqual(len(g.bodyIds), len(g.indices))

    def test_group_modalities_follow_the_sense_table(self):
        for g in self.groups:
            modality, role, direction, _, _ = pp.SENSE[(g.organ, g.subpop if g.organ == "chordotonal" else None)]
            self.assertEqual(g.modality, modality, g.key)
            self.assertEqual(g.role, role, g.key)
            self.assertEqual(g.direction, direction, g.key)
            self.assertIn(g.confidence, ("high", "medium"), g.key)
            self.assertEqual(g.key, f"{g.leg}_{g.side}/{g.organ}" + (f"_{g.subpop}" if g.subpop else "") + f"/{g.modality}")
        self.assertIn("T3_right/chordotonal_claw/position", self.by_key)
        self.assertEqual(self.by_key["T3_right/chordotonal_claw/position"].confidence, "high")
        self.assertEqual(self.by_key["T2_left/chordotonal_claw/position"].confidence, "medium")   # by type code
        self.assertIn("T1_left/campaniform/contact", self.by_key)
        self.assertIn("T2_left/hair_plate/position", self.by_key)
        self.assertNotIn("T3_left/hair_plate/position", self.by_key)

    def test_every_joint_is_mapped_to_a_nonempty_group_or_listed_unmapped(self):
        names = [j["name"] for j in self.joints]
        mapped = [m["name"] for m in self.prop.mapped]
        unmapped = [u["name"] for u in self.prop.unmapped]
        self.assertEqual(sorted(mapped + unmapped), sorted(names))
        self.assertFalse(set(mapped).intersection(unmapped))
        for m in self.prop.mapped:
            self.assertGreater(len(m["groups"]), 0, m["name"])
            for k in m["groups"]:
                self.assertGreater(len(self.by_key[k].indices), 0, k)
            self.assertEqual(m["range"], self.ranges[m["name"]])
        for u in self.prop.unmapped:
            self.assertTrue(u["reason"], u["name"])
        for L in LEGS:
            for S in SIDES:
                self.assertIn(f"tibia_{L}_{S}", mapped)
        self.assertIn("coxa_T3_left", unmapped)
        self.assertIn("no driven thorax-coxa group", [u for u in self.prop.unmapped if u["name"] == "coxa_T3_left"][0]["reason"])
        self.assertIn("coxa_T2_left", mapped)
        self.assertIn("femur_T1_left", unmapped)
        self.assertEqual(len(self.prop.tips), 6)
        self.assertEqual(self.prop.unmapped_tips, [])

    def test_measured_range_beats_ctrl_range(self):
        entry = {"name": "tibia_T1_left", "ctrl_range": [-1.0, 1.0]}
        self.assertEqual(pp.joint_range(entry, {"tibia_T1_left": [-1.35, 1.3]}), [-1.35, 1.3])
        self.assertEqual(pp.joint_range(entry, {}), [-1.0, 1.0])
        with self.assertRaises(ValueError):
            pp.joint_range({"name": "x"}, {})


class TestDrive(Fake):
    def test_drive_dict_has_disjoint_int_tuple_keys_and_rates_in_range(self):
        d = self.prop.drive(fake_state())
        self.assertEqual(len(d), len(self.prop.channels))
        seen = set()
        for k, v in d.items():
            self.assertIsInstance(k, tuple)
            self.assertTrue(all(isinstance(i, int) for i in k))
            self.assertFalse(seen.intersection(k))
            seen.update(k)
            self.assertTrue(np.isfinite(v))
            self.assertTrue(0.0 <= v <= pp.CONSTANTS.rate_max_hz)

    def test_rates_move_with_angle_velocity_and_contact(self):
        claw, hook, club = ("T1_left/chordotonal_claw/position", "T1_left/chordotonal_hook/velocity",
                            "T1_left/chordotonal_club/velocity")
        cam, other = "T1_left/campaniform/contact", "T2_right/chordotonal_claw/position"
        r0 = self.prop.rates(fake_state(angle=-0.5, velocity=0.0, contact=0.0))
        r1 = self.prop.rates(fake_state(angle=0.5, velocity=0.0, contact=0.0))
        self.assertGreater(r1[claw], r0[claw])
        self.assertEqual(r0[hook], 0.0)
        self.assertEqual(r0[cam], 0.0)
        self.assertEqual(r0[other], r1[other])
        r2 = self.prop.rates(fake_state(angle=0.5, velocity=-4.0, contact=0.0))
        self.assertGreater(r2[hook], r1[hook])
        self.assertGreater(r2[club], r1[club])
        self.assertEqual(r2[claw], r1[claw])
        r3 = self.prop.rates(fake_state(angle=0.5, velocity=-4.0, contact=0.4))
        self.assertGreater(r3[cam], 0.0)
        self.assertEqual(r3[hook], r2[hook])
        r4 = self.prop.rates(fake_state(angle=0.5, velocity=-4.0, contact=0.8))
        self.assertGreater(r4[cam], r3[cam])

    def test_state_as_arrays_and_alternative_contact_keys(self):
        st = fake_state(angle=0.7, velocity=3.0, contact=0.5)
        ref = self.prop.rates(st)
        arr = dict(st)
        arr["joint_angles"] = np.array([st["joint_angles"][j["name"]] for j in self.joints])
        arr["joint_velocities"] = np.array([st["joint_velocities"][j["name"]] for j in self.joints])
        arr["contacts"] = [st["contacts"][f"{L}_{S}"] for L in LEGS for S in SIDES]
        self.assertEqual(self.prop.rates(arr), ref)
        for key in ("touch_claw_T1_left", "T1_L", "tarsal_claw_T1_left_collision", ("T1", "left")):
            alt = dict(st)
            alt["contacts"] = {key: 0.5}
            self.assertEqual(self.prop.rates(alt)["T1_left/campaniform/contact"], ref["T1_left/campaniform/contact"])
            self.assertEqual(self.prop.rates(alt)["T2_right/campaniform/contact"], 0.0)
        alt = dict(st)
        alt["contacts"] = {"T1_left": True}
        self.assertAlmostEqual(self.prop.rates(alt)["T1_left/campaniform/contact"],
                               pp.CONSTANTS.rate_max_hz * pp.CONSTANTS.contact_flag_load)

    def test_merge_drives_keeps_everything_and_rejects_overlap(self):
        dn = {(1, 2): 150.0}
        d = self.prop.drive(fake_state())
        merged = pp.merge_drives(dn, d)
        self.assertEqual(len(merged), len(d) + 1)
        self.assertEqual(merged[(1, 2)], 150.0)
        first = next(iter(d))
        with self.assertRaises(ValueError):
            pp.merge_drives(d, {(first[0],): 1.0})


class TestDocument(Fake):
    def build(self):
        return pp.build_proprio_map(ann=self.ann, graph=self.graph, joints=self.joints, ranges=self.ranges,
                                    annotations_path=Path("no-such-annotations.feather"), graph_path=Path("no-such-graph.npz"))

    def test_json_is_deterministic_and_round_trips(self):
        a, b = self.build(), self.build()
        self.assertEqual(pp.to_json(a), pp.to_json(b))
        doc = json.loads(pp.to_json(a))
        self.assertEqual(doc["counts"]["proprioceptors"], len(self.neurons))
        self.assertEqual(doc["counts"]["driven_total"], sum(len(g.indices) for g in self.groups))
        self.assertEqual(doc["counts"]["by_status"]["ambiguous"], 1)
        self.assertEqual(len(doc["groups"]), len(self.groups))
        self.assertEqual(len(doc["joints"]["mapped"]) + len(doc["joints"]["unmapped"]), 66)
        self.assertEqual(doc["counts"]["bristles"]["mechanosensory_tactile_on_leg_nerves"]["n"], 3)
        self.assertEqual(doc["counts"]["bristles"]["gustatory_leg_bristle"]["n"], 1)
        self.assertEqual(doc["provenance"]["annotations_md5"], None)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proprio_map.json"
            out.write_text(pp.to_json(a), encoding="utf-8")
            back = pp.load_groups(out)
        self.assertEqual([g.key for g in back], [g.key for g in self.groups])
        for g1, g2 in zip(back, self.groups):
            np.testing.assert_array_equal(g1.indices, g2.indices)
            self.assertEqual(g1.direction, g2.direction)
        again = pp.Proprioception(back, self.joints, self.ranges)
        self.assertEqual(again.rates(fake_state(angle=0.3, velocity=2.0, contact=0.2)),
                         self.prop.rates(fake_state(angle=0.3, velocity=2.0, contact=0.2)))


class TestRealData(unittest.TestCase):
    """The real annotations, read once; skipped where the sibling checkout is absent. No brain is loaded."""
    @classmethod
    def setUpClass(cls):
        from therealfly.data import ANNOTATIONS, GRAPH, load_annotations, load_graph_index
        if not (ANNOTATIONS.exists() and GRAPH.exists() and pp.ACTUATORS_JSON.exists()):
            raise unittest.SkipTest("real annotations / graph / actuators.json not present")
        cls.ann = load_annotations()
        cls.graph = load_graph_index()
        cls.doc = pp.build_proprio_map(ann=cls.ann, graph=cls.graph)

    def test_written_file_matches_fresh_build(self):
        if not pp.OUTPUT.exists():
            self.skipTest("build/proprio_map.json not built yet")
        on_disk = json.loads(pp.OUTPUT.read_text(encoding="utf-8"))
        self.assertEqual(on_disk, json.loads(pp.to_json(self.doc)))

    def test_counts_agree_with_the_annotations(self):
        c = self.doc["counts"]
        m = self.ann["superclass"].isin(pp.SENSORY_SUPERCLASSES) & (self.ann["class"] == pp.PROPRIOCEPTIVE_CLASS)
        self.assertEqual(c["proprioceptors"], int(m.sum()))
        sub = self.ann.loc[m, "subclass"]
        self.assertGreaterEqual(c["by_organ"]["chordotonal"], int((sub == "chordotonal organ").sum()))
        self.assertEqual(c["by_organ"]["campaniform"], int((sub == "campaniform sensilla").sum()))
        self.assertGreaterEqual(c["by_organ"]["hair_plate"], int((sub == "hair plate").sum()))
        self.assertEqual(c["soma_neuromere_present"], 0)
        self.assertEqual(sum(c["by_status"].values()), c["proprioceptors"])

    def test_every_driven_index_is_a_sensory_neuron_of_the_graph(self):
        sc, bodies = self.graph["superclass"], self.graph["bodies"]
        for g in self.doc["groups"]:
            for i, b in zip(g["indices"], g["bodyIds"]):
                self.assertIn(sc[i], pp.SENSORY_SUPERCLASSES, g["key"])
                self.assertEqual(int(bodies[i]), b)

    def test_every_leg_and_side_has_position_velocity_and_contact_groups(self):
        keys = set(g["key"] for g in self.doc["groups"])
        for L in LEGS:
            for S in SIDES:
                self.assertIn(f"{L}_{S}/chordotonal_claw/position", keys)
                self.assertTrue({f"{L}_{S}/chordotonal_hook/velocity", f"{L}_{S}/chordotonal_club/velocity"} & keys, (L, S))
                self.assertIn(f"{L}_{S}/hair_plate/position", keys)
                self.assertIn(f"{L}_{S}/campaniform/contact", keys)
        self.assertEqual(len(self.doc["joints"]["mapped"]), 12)
        self.assertEqual(len(self.doc["leg_tips"]["mapped"]), 6)

    def test_fly_weight_constant_matches_the_measured_body(self):
        body = json.loads(pp.ACTUATORS_JSON.read_text(encoding="utf-8"))
        self.assertAlmostEqual(pp.FLY_WEIGHT_DYN, body["counts"]["fly_weight_dyn"], places=9)
        self.assertEqual(len(pp.joints_from_actuators_json()), 66)


if __name__ == "__main__":
    unittest.main()
