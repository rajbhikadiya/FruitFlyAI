
import csv
from pathlib import Path
from collections import defaultdict


CSV_PATH = Path("build/t1_actuator_calibration.csv")

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Calibration CSV not found: {CSV_PATH.resolve()}"
    )


# Load measurements.
measurements = defaultdict(dict)

with CSV_PATH.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    required_columns = {
        "joint",
        "side",
        "control",
        "baseline_adjusted_change_rad",
    }

    if not required_columns.issubset(reader.fieldnames or []):
        raise ValueError(
            f"CSV is missing required columns: "
            f"{required_columns - set(reader.fieldnames or [])}"
        )

    for row in reader:
        joint = row["joint"]
        side = row["side"]
        control = float(row["control"])
        response = float(row["baseline_adjusted_change_rad"])

        measurements[joint][(side, control)] = response


print("=== T1 ACTUATOR RESPONSE ANALYSIS ===")
print("Source:", CSV_PATH.resolve())
print("Joints:", len(measurements))

all_checks_passed = True

for joint in sorted(measurements):
    values = measurements[joint]

    print(f"\n--- {joint} ---")

    for side in ("left", "right"):
        positive = values.get((side, 0.05))
        negative = values.get((side, -0.05))

        if positive is None or negative is None:
            print(f"{side}: Missing control measurements")
            all_checks_passed = False
            continue

        direction_ok = positive > 0 and negative < 0

        print(
            f"{side:5s} | "
            f"+0.05: {positive:+.6f} rad | "
            f"-0.05: {negative:+.6f} rad | "
            f"direction: {'PASS' if direction_ok else 'CHECK'}"
        )

        if not direction_ok:
            all_checks_passed = False

    left_positive = values.get(("left", 0.05))
    right_positive = values.get(("right", 0.05))
    left_negative = values.get(("left", -0.05))
    right_negative = values.get(("right", -0.05))

    if None not in (
        left_positive,
        right_positive,
        left_negative,
        right_negative,
    ):
        positive_difference = abs(left_positive - right_positive)
        negative_difference = abs(left_negative - right_negative)

        print(
            "Left/right difference | "
            f"+0.05: {positive_difference:.6f} rad | "
            f"-0.05: {negative_difference:.6f} rad"
        )


print("\n=== OVERALL RESULT ===")

if all_checks_passed:
    print("PASS: All available positive/negative response checks passed.")
else:
    print("CHECK: One or more measurements are missing or unexpected.")

print("\nNOTE:")
print("- This is a physical MuJoCo response comparison.")
print("- It does not validate biological motor-neuron signs.")
print("- Do not modify the coupling sign map based on this report alone.")
