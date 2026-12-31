"""
The documents say what the code and the result file say.

Why these exist. The first write-up of stage 1 misquoted its own json (a
VNC range that hid the low seed, a harmonic sentence its own table
contradicted, an M3 count from a phase statistic with a defect);
body/NOTES.md and body/coupling.py disagreed on the one number that turns
firing into torque; the README's layout omitted modules and tests that
were in the tree; and the repository had no licence. Each check here pins
one of those to its source: the result json, the motor map, the body
inventory, the coupling constant, the tree.
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
NOTES = ROOT / "body" / "NOTES.md"
LICENSE = ROOT / "LICENSE"
RESULT = ROOT / "build" / "cord_rhythm.json"
MOTOR_MAP = ROOT / "build" / "motor_map.json"
ACTUATORS = ROOT / "body" / "actuators.json"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def as_int(s: str) -> int:
    return int(s.replace(",", ""))


class TestLayout(unittest.TestCase):
    def setUp(self):
        self.readme = read(README)
        m = re.search(r"## Layout\s*```(.*?)```", self.readme, re.S)
        self.assertIsNotNone(m, "README has no Layout block")
        self.layout = m.group(1)

    def test_every_module_is_listed(self):
        for pkg in ("therealfly", "cord", "body"):
            for p in sorted((ROOT / pkg).glob("*.py")):
                if p.name == "__init__.py":
                    continue
                self.assertIn(f"{pkg}/{p.name}", self.layout, f"{pkg}/{p.name} is missing from README Layout")

    def test_every_test_file_is_listed_with_its_count(self):
        for p in sorted((ROOT / "tests").glob("test_*.py")):
            n = len(re.findall(r"^\s+def test_", read(p), re.M))
            m = re.search(rf"^tests/{re.escape(p.name)}\s+(\d+) checks", self.layout, re.M)
            self.assertIsNotNone(m, f"tests/{p.name} is missing from README Layout")
            self.assertEqual(int(m.group(1)), n, f"tests/{p.name}: README says {m.group(1)} checks, the file has {n}")

    def test_no_placeholders_left(self):
        for token in ("RERUN_NOTE", "TESTDOCS_COUNT"):
            self.assertNotIn(token, self.readme)


class TestOneR(unittest.TestCase):
    """NOTES.md and coupling.py write the same R, and NOTES records the change."""

    def test_notes_and_coupling_agree(self):
        from body import coupling
        notes = read(NOTES)
        m = re.search(r"CHOSEN scales: R = (\d+(?:\.\d+)?) Hz", notes)
        self.assertIsNotNone(m, "NOTES.md no longer states R")
        self.assertEqual(float(m.group(1)), coupling.RATE_SCALE_HZ)
        self.assertIn("R changed once, in writing", notes)
        # coupling.py must not cite a preregistration document that does not exist
        self.assertNotIn("stage-2 preregistration", read(ROOT / "body" / "coupling.py"))


class TestStageOneNumbers(unittest.TestCase):
    """The README's stage-1 numbers are the json's."""

    @classmethod
    def setUpClass(cls):
        if not RESULT.exists():
            raise unittest.SkipTest("build/cord_rhythm.json not produced yet")
        cls.res = json.loads(read(RESULT))
        cls.readme = read(README)
        cls.drive = cls.res["per_seed"]["DRIVE"]

    def test_vnc_fired_range(self):
        lo = min(r["vnc_neurons_fired"] for r in self.drive.values())
        hi = max(r["vnc_neurons_fired"] for r in self.drive.values())
        m = re.search(r"\(([\d,]+)-([\d,]+) of 22,743", self.readme)
        self.assertIsNotNone(m)
        self.assertEqual((as_int(m.group(1)), as_int(m.group(2))), (lo, hi))

    def test_brain_fired_range(self):
        lo = min(r["brain_neurons_fired"] for r in self.drive.values())
        hi = max(r["brain_neurons_fired"] for r in self.drive.values())
        m = re.search(r"([\d,]+)-([\d,]+) brain neurons", self.readme)
        self.assertIsNotNone(m)
        self.assertEqual((as_int(m.group(1)), as_int(m.group(2))), (lo, hi))

    def test_verdict_counts(self):
        v = self.res["verdicts"]
        self.assertFalse(self.res["PASS"])
        self.assertIn("**FAIL**", self.readme)
        self.assertIn(f"| >= 5 / 6 | {v['m1']['drive_seeds_passing']} / 6", self.readme)
        segs = v["m2"]["segments"]
        self.assertIn(f"(T1 {segs['T1']['seeds_passing']}/6, T2 {segs['T2']['seeds_passing']}/6, "
                      f"T3 {segs['T3']['seeds_passing']}/6 seeds", self.readme)
        m3 = v["m3"]["joints"]["femur-tibia"]
        self.assertIn(f"{m3['legs_passing']} / 6 (seeds anti-phase: "
                      + ", ".join(f"{k} {x['seeds_passing']}" for k, x in m3["legs"].items()), self.readme)
        self.assertIn(f"| >= 5 / 6 | **{v['m4']['scrambled_seeds_failing']} / 6**", self.readme)

    def test_m1_peak_frequency_as_written(self):
        hz = sorted({round(r["m1"]["peak_hz"], 1) for r in self.drive.values()})
        self.assertEqual(len(hz), 1, hz)
        self.assertIn(f"peak at {hz[0]:.1f} Hz", self.readme)
        lo, hi = self.res["per_seed"]["DRIVE"]["0"]["m1"]["band_lags_bins"]
        self.assertEqual((lo, hi), (34, 100))
        self.assertIn(f"{lo}-{hi} bins", self.readme)

    def test_m3_negative_peaks_as_written(self):
        passes = [a for r in self.drive.values() for a in r["m3"]["femur-tibia"].values() if a["passed"]]
        neg = sum(1 for a in passes if not a["peak_positive"])
        self.assertIn(f"in {neg} of those {len(passes)} pairs the cross-correlation is negative at its peak", self.readme)


class TestBodyNotesNumbers(unittest.TestCase):
    def test_promotor_named_only_in_t1(self):
        mm = json.loads(read(MOTOR_MAP))
        counts = {leg: mm["summary"]["leg"][leg]["by_type"].get("Tergopleural/Pleural promotor MN", 0)
                  for leg in ("T1", "T2", "T3")}
        self.assertEqual(counts, {"T1": 8, "T2": 0, "T3": 0})
        self.assertIn("the promotor type is named only in T1 (8 cells; T2 0, T3 0", read(NOTES))

    def test_t3_claw_depth_as_measured(self):
        z = json.loads(read(ACTUATORS))["standing_pose"]["claw_lowest_point_above_floor_cm"]
        um = sorted(-z[k] * 1e4 for k in z if "T3" in k)
        self.assertEqual(len(um), 2)
        self.assertIn(f"T3 {um[0]:.1f}-{um[1]:.1f} um into the plane", read(NOTES))


class TestLicence(unittest.TestCase):
    def test_license_file_and_readme_agree(self):
        self.assertTrue(LICENSE.exists(), "no LICENSE file")
        self.assertIn("MIT License", read(LICENSE))
        readme = read(README)
        for s in ("This repository is MIT", "Apache-2.0", "CC-BY 4.0", "10.1038/s41586-025-09029-4"):
            self.assertIn(s, readme)


class TestRepoScaffold(unittest.TestCase):
    """The scaffold files hold: pinned requirements, no oversized result file, a
    day record that quotes the verdict it records."""

    def test_requirements_are_pinned(self):
        # A public repo that says "exact versions installed" must not carry a loose pin.
        for name in ("requirements.txt", "requirements-body-py312.txt"):
            for line in read(ROOT / name).splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                pinned = "==" in s or re.search(r"@ git\+\S+@[0-9a-f]{40}$", s) is not None
                self.assertTrue(pinned, f"{name}: unpinned line {s!r}")

    def test_no_unignored_build_file_over_5_mb(self):
        # git cannot ignore by size; this is the rule .gitignore states in words.
        import shutil
        import subprocess
        if shutil.which("git") is None or not (ROOT / ".git").exists():
            raise unittest.SkipTest("not a git checkout")
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "build"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout
        limit = 5 * 1024 * 1024
        big = [p for p in out.splitlines() if (ROOT / p).is_file() and (ROOT / p).stat().st_size > limit]
        self.assertEqual(big, [], f"files over 5 MB that are not gitignored: {big}")

    def test_day1_records_the_verdict(self):
        if not RESULT.exists():
            raise unittest.SkipTest("build/cord_rhythm.json not produced yet")
        res = json.loads(read(RESULT))
        day1 = read(ROOT / "docs" / "day1.md")
        v = res["verdicts"]
        self.assertFalse(res["PASS"])
        self.assertIn("PASS = False", day1)
        self.assertIn(f"M1 {v['m1']['drive_seeds_passing']}/6", day1)
        self.assertIn(f"M2 {v['m2']['segments_passing']}/3", day1)
        self.assertIn(f"SCRAMBLED fails M1 on {v['m4']['scrambled_seeds_failing']}/6", day1)


if __name__ == "__main__":
    unittest.main()
