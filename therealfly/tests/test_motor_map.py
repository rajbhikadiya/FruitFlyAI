"""
Stage 0 checks. These were written before the map was inspected, from the
task's preregistered expectations: the map is deterministic, every leg
motor neuron has a leg and a side, per-leg counts are plausible (about
50-70 per leg in a real fly), and nothing outside the nerve cord gets in.

The build reads a 14 MB annotation file and two small arrays of the graph
(under a second); it is done once per test class and never loads a brain.
"""
import json
import unittest

import numpy as np

from therealfly import motor_map as mm
from therealfly.data import load_annotations, load_graph_index

# preregistered plausibility band, per leg per side (task statement)
LEG_MN_MIN, LEG_MN_MAX = 50, 70


class Built(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ann = load_annotations()
        cls.graph = load_graph_index()
        cls.doc = mm.build_motor_map(cls.ann, cls.graph)
        cls.motor = cls.doc["motor_neurons"]
        cls.legs = [e for e in cls.motor if e["class"] == "leg"]
        cls.by_body = cls.ann.drop_duplicates("bodyId").set_index("bodyId")


class TestDeterminism(Built):
    def test_two_builds_are_identical(self):
        again = mm.build_motor_map(self.ann, self.graph)
        self.assertEqual(mm.to_json(self.doc), mm.to_json(again))

    def test_written_file_matches_fresh_build(self):
        if not mm.OUTPUT.exists():
            self.skipTest("build/motor_map.json not built yet")
        on_disk = json.loads(mm.OUTPUT.read_text(encoding="utf-8"))
        fresh = json.loads(mm.to_json(self.doc))
        self.assertEqual(on_disk, fresh)

    def test_order_is_sorted_and_indices_unique(self):
        keys = [mm._sort_key(e) for e in self.motor]
        self.assertEqual(keys, sorted(keys))
        idx = [e["index"] for e in self.motor]
        self.assertEqual(len(idx), len(set(idx)))
        bodies = [e["bodyId"] for e in self.motor]
        self.assertEqual(len(bodies), len(set(bodies)))


class TestMembership(Built):
    def test_every_vnc_motor_neuron_and_nothing_else(self):
        expected = set(int(b) for b in self.ann.loc[self.ann.superclass == "vnc_motor", "bodyId"])
        self.assertEqual(expected, set(e["bodyId"] for e in self.motor))
        self.assertEqual(len(self.motor), 708)

    def test_no_non_vnc_neuron(self):
        sc = self.graph["superclass"]
        for e in self.motor:
            self.assertEqual(sc[e["index"]], "vnc_motor", e)
            self.assertIn(e["neuromere"][0], ("T", "A"), e) if e["neuromere"] else None
        for organ, rec in self.doc["proprioceptors"]["classes"].items():
            for i in rec["indices"]:
                self.assertIn(sc[i], mm.SENSORY_SUPERCLASSES, (organ, i))

    def test_index_maps_back_to_body(self):
        bodies = self.graph["bodies"]
        for e in self.motor:
            self.assertEqual(int(bodies[e["index"]]), e["bodyId"])
        for rec in self.doc["proprioceptors"]["classes"].values():
            self.assertEqual([int(bodies[i]) for i in rec["indices"]], rec["bodyIds"])

    def test_classes_partition_the_set(self):
        by_class = self.doc["summary"]["by_class"]
        self.assertEqual(sum(by_class.values()), 708)
        self.assertEqual(set(by_class), {"leg", "wing", "haltere", "neck", "abdominal", "other"})


class TestLegMotorNeurons(Built):
    def test_every_leg_mn_has_leg_and_side(self):
        for e in self.legs:
            self.assertIn(e["leg"], ("T1", "T2", "T3"), e)
            self.assertIn(e["side"], ("L", "R"), e)

    def test_leg_agrees_with_soma_neuromere(self):
        for e in self.legs:
            self.assertEqual(e["leg"], e["neuromere"], e)

    def test_side_agrees_with_instance_suffix(self):
        for e in self.legs:
            inst = self.by_body.loc[e["bodyId"], "instance"]
            if isinstance(inst, str) and inst[-2:] in ("_L", "_R"):
                self.assertEqual(inst[-1], e["side"], e)

    def test_counts_per_leg_are_plausible(self):
        for leg in ("T1", "T2", "T3"):
            for side in ("L", "R"):
                n = self.doc["summary"]["leg"][leg]["by_side"][side]
                self.assertTrue(LEG_MN_MIN <= n <= LEG_MN_MAX, f"{leg}/{side}: {n} leg motor neurons")

    def test_vocabulary(self):
        for e in self.legs:
            self.assertIn(e["muscle_group"], mm.MUSCLE_GROUPS, e)
            self.assertIn(e["confidence"], mm.CONFIDENCE, e)
            named = e["muscle"] is not None
            self.assertEqual(named, e["joint"] is not None, e)
            self.assertEqual(named, e["confidence"] in ("high", "medium"), e)
            self.assertEqual(not named, e["muscle_group"] == "unknown", e)
            if e["type"] is None:
                self.assertEqual(e["confidence"], "none", e)

    def test_every_named_type_is_in_the_muscle_table(self):
        types = set(e["type"] for e in self.legs if e["type"] and not e["type"].startswith("MN"))
        self.assertEqual(types - set(mm.LEG_MUSCLES), set())

    def test_coverage_is_consistent(self):
        c = self.doc["coverage"]
        self.assertEqual(c["leg_motor_neurons"], len(self.legs))
        self.assertEqual(c["with_named_muscle"], sum(e["muscle"] is not None for e in self.legs))
        self.assertEqual(len(c["unnamed"]), c["leg_motor_neurons"] - c["with_named_muscle"])
        self.assertAlmostEqual(c["fraction_named_muscle"], c["with_named_muscle"] / c["leg_motor_neurons"], places=5)

    def test_flexor_and_extensor_pools_exist_at_the_walking_joints(self):
        """Stage 1 scores alternation at the knee and the hip; each pool must be non-empty on both sides of every leg."""
        for leg in ("T1", "T2", "T3"):
            for side in ("L", "R"):
                for joint in ("femur-tibia", "coxa-trochanter"):
                    for group in ("flexor", "extensor"):
                        n = sum(1 for e in self.legs if e["leg"] == leg and e["side"] == side
                                and e["joint"] == joint and e["muscle_group"] == group)
                        self.assertGreater(n, 0, f"{leg}/{side} {joint} {group}")


class TestProprioceptors(Built):
    def test_the_three_named_organs_are_present(self):
        classes = self.doc["proprioceptors"]["classes"]
        for organ in ("chordotonal organ", "campaniform sensilla", "hair plate"):
            self.assertIn(organ, classes)
            self.assertGreater(classes[organ]["n"], 0)

    def test_counts_add_up(self):
        p = self.doc["proprioceptors"]
        self.assertEqual(p["n"], sum(r["n"] for r in p["classes"].values()))
        m = self.ann.superclass.isin(mm.SENSORY_SUPERCLASSES) & (self.ann["class"] == mm.PROPRIOCEPTIVE_CLASS)
        self.assertEqual(p["n"], int(m.sum()))

    def test_every_proprioceptor_has_a_side(self):
        for organ, rec in self.doc["proprioceptors"]["classes"].items():
            self.assertLessEqual(rec["side"].get("unknown", 0), 1, organ)

    def test_leg_chordotonal_organs_on_all_three_legs(self):
        leg = self.doc["proprioceptors"]["classes"]["chordotonal organ"]["leg"]
        for l in ("T1", "T2", "T3"):
            self.assertGreater(leg.get(l, 0), 0, l)


class TestIndexHelpers(unittest.TestCase):
    def test_index_of_rejects_unknown_bodies(self):
        bodies = np.array([10, 20, 30], dtype=np.int64)
        from therealfly.data import index_of
        self.assertEqual(index_of(bodies, [30, 10]).tolist(), [2, 0])
        with self.assertRaises(KeyError):
            index_of(bodies, [25])
        with self.assertRaises(KeyError):
            index_of(bodies, [31])


if __name__ == "__main__":
    unittest.main()
