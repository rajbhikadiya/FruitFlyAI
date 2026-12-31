
import csv
from pathlib import Path

import mujoco
from body.mujoco_body import MujocoBody


ACTUATORS = [
    f"{joint}_{segment}_{side}"
    for segment in ("T2", "T3")
    for joint in ("coxa", "femur", "tibia", "tarsus")
    for side in ("left", "right")
]

TEST_CONTROLS = (0.0, 0.05, -0.05)

SETTLE_TIME_S = 0.05
MEASURE_TIME_S = 0.02
INITIAL_ANGLE = 0.5

OUTPUT = Path("build/t2_t3_actuator_calibration.csv")


def find_actuator(model, name):
    for i in range(model.nu):
        actuator_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, i
        )
        if actuator_name == name:
            return i

    raise ValueError(f"Actuator not found: {name}")


def find_joint(model, name):
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_JOINT, i
        )
        if joint_name == name:
            return i

    raise ValueError(f"Joint not found: {name}")


def read_angle(model, data, joint_id):
    qpos_index = int(model.jnt_qposadr[joint_id])
    return float(data.qpos[qpos_index])


def run_trial(body, actuator_name, joint_id, control):
    body.reset()

    model = body.model
    data = body.data

    joint_qpos = int(model.jnt_qposadr[joint_id])
    data.qpos[joint_qpos] = INITIAL_ANGLE

    mujoco.mj_forward(model, data)

    controls = {actuator_name: control}

    initial_angle = read_angle(model, data, joint_id)

    settle_steps = round(SETTLE_TIME_S / model.opt.timestep)
    measure_steps = round(MEASURE_TIME_S / model.opt.timestep)

    for _ in range(settle_steps):
        body.set_ctrl(controls)
        mujoco.mj_step(model, data)

    settled_angle = read_angle(model, data, joint_id)

    for _ in range(measure_steps):
        body.set_ctrl(controls)
        mujoco.mj_step(model, data)

    final_angle = read_angle(model, data, joint_id)

    return {
        "control": control,
        "initial": initial_angle,
        "settled": settled_angle,
        "final": final_angle,
        "measure_change": final_angle - settled_angle,
        "total_change": final_angle - initial_angle,
    }


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    body = MujocoBody(
        mode="force",
        timestep_s=0.0001,
    )

    rows = []

    try:
        model = body.model

        print("=== T2 AND T3 BATCH CALIBRATION ===")
        print("Actuators to test:", len(ACTUATORS))
        print("Controls:", TEST_CONTROLS)

        for actuator_name in ACTUATORS:
            print(f"\n\n========== {actuator_name} ==========")

            actuator_id = find_actuator(model, actuator_name)
            joint_id = find_joint(model, actuator_name)

            print(
                "Joint range:",
                model.jnt_range[joint_id].tolist(),
            )
            print(
                "Control range:",
                model.actuator_ctrlrange[actuator_id].tolist(),
            )

            results = []

            for control in TEST_CONTROLS:
                result = run_trial(
                    body,
                    actuator_name,
                    joint_id,
                    control,
                )

                results.append(result)

                print(f"\nControl: {control:+.2f}")
                print(
                    f"Initial angle: "
                    f"{result['initial']:+.6f} rad"
                )
                print(
                    f"After settling: "
                    f"{result['settled']:+.6f} rad"
                )
                print(
                    f"Final angle: "
                    f"{result['final']:+.6f} rad"
                )
                print(
                    f"Measurement change: "
                    f"{result['measure_change']:+.6f} rad"
                )

            baseline = results[0]["measure_change"]

            print("\nBaseline-adjusted responses:")

            for result in results:
                adjusted = result["measure_change"] - baseline

                print(
                    f"Control {result['control']:+.2f}: "
                    f"{adjusted:+.6f} rad"
                )

                rows.append({
                    "actuator": actuator_name,
                    "control": result["control"],
                    "initial_angle_rad": result["initial"],
                    "settled_angle_rad": result["settled"],
                    "final_angle_rad": result["final"],
                    "measurement_change_rad": result["measure_change"],
                    "baseline_adjusted_change_rad": adjusted,
                    "measurement_time_s": MEASURE_TIME_S,
                })

        fields = [
            "actuator",
            "control",
            "initial_angle_rad",
            "settled_angle_rad",
            "final_angle_rad",
            "measurement_change_rad",
            "baseline_adjusted_change_rad",
            "measurement_time_s",
        ]

        with OUTPUT.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        print("\n\n=== BATCH TEST COMPLETED ===")
        print("Actuators tested:", len(ACTUATORS))
        print("Measurement rows:", len(rows))
        print("CSV saved:", OUTPUT.resolve())

    finally:
        body.close()


if __name__ == "__main__":
    main()
