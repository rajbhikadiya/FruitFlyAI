
import csv
from pathlib import Path
from collections import defaultdict

CSV_PATH = Path("build/all_actuator_calibration.csv")

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {CSV_PATH.resolve()}"
    )

# Store measurements by actuator and control.
measurements = defaultdict(dict)

with CSV_PATH.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    required = {
        "actuator",
        "control",
        "measurement_change_rad",
        "baseline_adjusted_change_rad",
    }

    missing = required - set(reader.fieldnames or [])

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    for row in reader:
        actuator = row["actuator"]
        control = float(row["control"])

        measurements[actuator][control] = {
            "raw": float(row["measurement_change_rad"]),
            "adjusted": float(
                row["baseline_adjusted_change_rad"]
            ),
        }


print("=== FULL ACTUATOR RESPONSE ANALYSIS ===")
print("Dataset:", CSV_PATH.resolve())
print("Actuators:", len(measurements))
print("Measurements:", sum(len(x) for x in measurements.values()))

direction_failures = []
missing_measurements = []
drift_values = {}

print("\n=== INDIVIDUAL ACTUATOR RESULTS ===")

for actuator in sorted(measurements):
    values = measurements[actuator]

    zero = values.get(0.0)
    positive = values.get(0.05)
    negative = values.get(-0.05)

    if zero is None or positive is None or negative is None:
        missing_measurements.append(actuator)
        print(f"\n{actuator}: INCOMPLETE")
        continue

    pos = positive["adjusted"]
    neg = negative["adjusted"]
    drift = zero["raw"]

    drift_values[actuator] = drift

    direction_ok = pos > 0 and neg < 0

    if not direction_ok:
        direction_failures.append(actuator)

    print(f"\n{actuator}")
    print(f"  Zero-control drift: {drift:+.6f} rad")
    print(f"  +0.05 response:     {pos:+.6f} rad")
    print(f"  -0.05 response:     {neg:+.6f} rad")
    print(
        "  Direction check:   "
        + ("PASS" if direction_ok else "CHECK")
    )


# Compare left and right actuators.
print("\n=== LEFT/RIGHT COMPARISON ===")

pair_differences = []

for actuator in sorted(measurements):
    parts = actuator.split("_")

    if len(parts) != 3:
        continue

    joint, segment, side = parts

    if side != "left":
        continue

    right_name = f"{joint}_{segment}_right"

    if right_name not in measurements:
        continue

    left = measurements[actuator]
    right = measurements[right_name]

    if not all(
        control in left and control in right
        for control in (0.05, -0.05)
    ):
        continue

    pos_diff = abs(
        left[0.05]["adjusted"] -
        right[0.05]["adjusted"]
    )

    neg_diff = abs(
        left[-0.05]["adjusted"] -
        right[-0.05]["adjusted"]
    )

    pair_differences.append(
        (joint, segment, pos_diff, neg_diff)
    )

    print(f"\n{joint} {segment}")
    print(f"  +0.05 difference: {pos_diff:.6f} rad")
    print(f"  -0.05 difference: {neg_diff:.6f} rad")


print("\n=== ZERO-CONTROL DRIFT SUMMARY ===")

if drift_values:
    largest = max(
        drift_values.items(),
        key=lambda item: abs(item[1])
    )

    print("Largest measured drift:", largest[0])
    print(f"Drift: {largest[1]:+.6f} rad")

    print("\nAll drifts:")
    for actuator, drift in sorted(drift_values.items()):
        print(f"  {actuator:22s}: {drift:+.6f} rad")


print("\n=== FINAL SUMMARY ===")
print("Actuators analysed:", len(measurements))
print("Direction failures:", len(direction_failures))
print("Missing measurements:", len(missing_measurements))
print("Left/right pairs compared:", len(pair_differences))

if direction_failures:
    print("\nActuators requiring direction review:")
    for name in direction_failures:
        print(" ", name)
else:
    print("PASS: All available adjusted responses have expected directions.")

if missing_measurements:
    print("\nIncomplete actuators:")
    for name in missing_measurements:
        print(" ", name)

print("\nIMPORTANT:")
print("- This checks MuJoCo physical actuator responses.")
print("- Left/right differences are diagnostic, not automatic failures.")
print("- One trial per control is not enough to establish repeatability.")
print("- This does not establish biological neural-to-motor signs.")
print("- Do not modify the coupling sign map from this report alone.")
