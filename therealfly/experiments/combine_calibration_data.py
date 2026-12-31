
import csv
from pathlib import Path
from collections import Counter

T1_FILE = Path("build/t1_actuator_calibration.csv")
T2_T3_FILE = Path("build/t2_t3_actuator_calibration.csv")

OUTPUT = Path("build/all_actuator_calibration.csv")

INPUT_FILES = [T1_FILE, T2_T3_FILE]

FIELDS = [
    "actuator",
    "joint",
    "segment",
    "side",
    "control",
    "initial_angle_rad",
    "settled_angle_rad",
    "final_angle_rad",
    "measurement_change_rad",
    "baseline_adjusted_change_rad",
    "measurement_time_s",
]


def main():
    rows = []
    actuator_names = set()

    for path in INPUT_FILES:
        if not path.exists():
            raise FileNotFoundError(
                f"Calibration file not found: {path.resolve()}"
            )

        with path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            reader = csv.DictReader(file)

            for row in reader:
                actuator = row["actuator"]
                joint, segment, side = actuator.split("_")

                actuator_names.add(actuator)

                rows.append({
                    "actuator": actuator,
                    "joint": joint,
                    "segment": segment,
                    "side": side,
                    "control": row["control"],
                    "initial_angle_rad": row["initial_angle_rad"],
                    "settled_angle_rad": row.get("settled_angle_rad", ""),
                    "final_angle_rad": row.get("final_angle_rad", ""),
                    "measurement_change_rad": row["measurement_change_rad"],
                    "baseline_adjusted_change_rad":
                        row["baseline_adjusted_change_rad"],
                    "measurement_time_s": row["measurement_time_s"],
                })

    # Validate the combined dataset.
    expected_actuators = 24
    expected_rows = 72

    if len(actuator_names) != expected_actuators:
        raise RuntimeError(
            f"Expected 24 actuators, found {len(actuator_names)}."
        )

    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Expected 72 measurement rows, found {len(rows)}."
        )

    counts = Counter(row["actuator"] for row in rows)

    incomplete = {
        actuator: count
        for actuator, count in counts.items()
        if count != 3
    }

    if incomplete:
        raise RuntimeError(
            f"Expected 3 measurements per actuator: {incomplete}"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print("=== COMBINED CALIBRATION DATASET ===")
    print("Segments: T1, T2, T3")
    print("Unique actuators:", len(actuator_names))
    print("Measurement rows:", len(rows))
    print("Rows per actuator: 3")
    print("Output:", OUTPUT.resolve())
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
