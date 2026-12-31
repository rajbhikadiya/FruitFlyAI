import csv
import statistics
from collections import defaultdict
from pathlib import Path


INPUT = Path("build/all_actuator_repeatability.csv")
OUTPUT = Path("build/repeatability_summary.csv")

CONTROLS = (0.0, 0.05, -0.05)


def mean(values):
    return statistics.mean(values) if values else 0.0


def std(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    measurements = defaultdict(dict)

    with INPUT.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            actuator = row["actuator"]
            control = float(row["control"])
            trial = int(row["trial"])

            measurements[actuator][(control, trial)] = {
                "change": float(row["measurement_change_rad"]),
                "initial": float(row["initial_angle_rad"]),
                "settled": float(row["settled_angle_rad"]),
                "final": float(row["final_angle_rad"]),
            }

    summary_rows = []

    print("=== REPEATABILITY ANALYSIS ===")
    print("Actuators:", len(measurements))

    direction_pass = 0
    direction_fail = 0

    for actuator, trials in sorted(measurements.items()):

        zero = [
            trials[(0.0, t)]["change"]
            for t in range(1, 6)
        ]

        positive = [
            trials[(0.05, t)]["change"] - trials[(0.0, t)]["change"]
            for t in range(1, 6)
        ]

        negative = [
            trials[(-0.05, t)]["change"] - trials[(0.0, t)]["change"]
            for t in range(1, 6)
        ]

        positive_mean = mean(positive)
        negative_mean = mean(negative)

        positive_consistent = all(x > 0 for x in positive)
        negative_consistent = all(x < 0 for x in negative)

        passed = positive_consistent and negative_consistent

        if passed:
            direction_pass += 1
        else:
            direction_fail += 1

        print(f"\n{actuator}")
        print(f"  Zero-control drift: {mean(zero):+.6f} rad")
        print(
            f"  +0.05 adjusted: {positive_mean:+.6f} rad "
            f"(SD {std(positive):.8f})"
        )
        print(
            f"  -0.05 adjusted: {negative_mean:+.6f} rad "
            f"(SD {std(negative):.8f})"
        )
        print(
            "  Direction consistency:",
            "PASS" if passed else "CHECK",
        )

        for control, values in (
            (0.0, zero),
            (0.05, positive),
            (-0.05, negative),
        ):
            summary_rows.append({
                "actuator": actuator,
                "control": control,
                "mean_response_rad": mean(values),
                "std_response_rad": std(values),
                "minimum_response_rad": min(values),
                "maximum_response_rad": max(values),
                "response_range_rad": max(values) - min(values),
                "all_trials_same_expected_direction": (
                    "PASS" if passed else "CHECK"
                ),
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        fields = [
            "actuator",
            "control",
            "mean_response_rad",
            "std_response_rad",
            "minimum_response_rad",
            "maximum_response_rad",
            "response_range_rad",
            "all_trials_same_expected_direction",
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n=== FINAL RESULTS ===")
    print("Actuators:", len(measurements))
    print("Direction consistent:", direction_pass)
    print("Need investigation:", direction_fail)
    print("Summary rows:", len(summary_rows))
    print("Summary saved:", OUTPUT.resolve())


if __name__ == "__main__":
    main()