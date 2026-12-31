
import csv
from pathlib import Path

OUTPUT = Path("build/t1_actuator_calibration.csv")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Baseline-adjusted measurement changes are calculated
# relative to the zero-control measurement for each joint.

measurements = {
    "femur_T1_left": {
        0.00: -0.011062,
        0.05:  0.064781,
       -0.05: -0.086404,
    },
    "femur_T1_right": {
        0.00: -0.011106,
        0.05:  0.064339,
       -0.05: -0.086521,
    },
    "tibia_T1_left": {
        0.00: -0.040728,
        0.05:  0.028959,
       -0.05: -0.096106,
    },
    "tibia_T1_right": {
        0.00: -0.042166,
        0.05:  0.025948,
       -0.05: -0.097543,
    },
    "coxa_T1_left": {
        0.00:  0.013556,
        0.05:  0.073255,
       -0.05: -0.050805,
    },
    "coxa_T1_right": {
        0.00:  0.012537,
        0.05:  0.066840,
       -0.05: -0.050729,
    },
    "tarsus_T1_left": {
        0.00: -0.002722,
        0.05:  0.034232,
       -0.05: -0.039797,
    },
    "tarsus_T1_right": {
        0.00: -0.004227,
        0.05:  0.032548,
       -0.05: -0.041054,
    },
}

fields = [
    "actuator",
    "joint",
    "side",
    "control",
    "initial_angle_rad",
    "measurement_change_rad",
    "baseline_adjusted_change_rad",
    "measurement_time_s",
]

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    for actuator, controls in measurements.items():
        baseline = controls[0.00]

        joint, side = actuator.rsplit("_", 1)

        for control, change in controls.items():
            writer.writerow({
                "actuator": actuator,
                "joint": joint,
                "side": side,
                "control": control,
                "initial_angle_rad": 0.5,
                "measurement_change_rad": change,
                "baseline_adjusted_change_rad": change - baseline,
                "measurement_time_s": 0.02,
            })

print("T1 calibration export successful.")
print("Actuators:", len(measurements))
print("Measurement rows:", sum(len(x) for x in measurements.values()))
print("Output:", OUTPUT.resolve())
