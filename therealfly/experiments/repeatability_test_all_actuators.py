import csv
from pathlib import Path

import mujoco
from body.mujoco_body import MujocoBody


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEGMENTS = ("T1", "T2", "T3")
JOINTS = ("coxa", "femur", "tibia", "tarsus")
SIDES = ("left", "right")

CONTROLS = (0.0, 0.05, -0.05)

TRIALS = 5

INITIAL_ANGLE = 0.5
SETTLE_TIME_S = 0.05
MEASURE_TIME_S = 0.02
TIMESTEP_S = 0.0001

OUTPUT = Path("build/all_actuator_repeatability.csv")


# --------------------------------------------------
# ACTUATOR AND JOINT NAMES
# --------------------------------------------------

def get_actuator_name(joint, segment, side):
    if segment == "T1" and joint == "coxa":
        return f"coxa_abduct_T1_{side}"

    if segment == "T1" and joint == "tarsus":
        return f"tarsus_T1_{side}"

    return f"{joint}_{segment}_{side}"


def find_id(model, object_type, name):
    for i in range(
        model.nu if object_type == mujoco.mjtObj.mjOBJ_ACTUATOR
        else model.njnt
    ):
        found = mujoco.mj_id2name(model, object_type, i)

        if found == name:
            return i

    raise ValueError(f"Could not find: {name}")


# --------------------------------------------------
# SINGLE TRIAL
# --------------------------------------------------

def run_trial(body, actuator_name, joint_name, control):

    body.reset()

    model = body.model
    data = body.data

    actuator_id = find_id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        actuator_name,
    )

    joint_id = find_id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name,
    )

    # Set the selected joint to the same initial angle.
    qpos_index = int(model.jnt_qposadr[joint_id])

    data.qpos[qpos_index] = INITIAL_ANGLE
    data.qvel[:] = 0.0

    mujoco.mj_forward(model, data)

    def read_angle():
        return float(data.qpos[qpos_index])

    initial_angle = read_angle()

    controls = {actuator_name: control}

    settle_steps = round(
        SETTLE_TIME_S / model.opt.timestep
    )

    measure_steps = round(
        MEASURE_TIME_S / model.opt.timestep
    )

    # Settling period.
    for _ in range(settle_steps):
        body.set_ctrl(controls)
        mujoco.mj_step(model, data)

    settled_angle = read_angle()

    # Measurement period.
    for _ in range(measure_steps):
        body.set_ctrl(controls)
        mujoco.mj_step(model, data)

    final_angle = read_angle()

    return {
        "initial": initial_angle,
        "settled": settled_angle,
        "final": final_angle,
        "change": final_angle - settled_angle,
        "total_change": final_angle - initial_angle,
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    body = MujocoBody(
        mode="force",
        timestep_s=TIMESTEP_S,
    )

    rows = []

    try:
        print("=== ACTUATOR REPEATABILITY TEST ===")
        print("Segments:", SEGMENTS)
        print("Trials per control:", TRIALS)
        print("Controls:", CONTROLS)

        for segment in SEGMENTS:
            for joint in JOINTS:
                for side in SIDES:

                    actuator = get_actuator_name(
                        joint,
                        segment,
                        side,
                    )

                    joint_name = actuator

                    actuator_id = find_id(
                        body.model,
                        mujoco.mjtObj.mjOBJ_ACTUATOR,
                        actuator,
                    )

                    # T1 tarsus and coxa use different actuator
                    # names from the old calibration labels.
                    joint_id = int(
                        body.model.actuator_trnid[actuator_id, 0]
                    )

                    if body.model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
                        raise ValueError(
                            f"{actuator} is not a joint transmission."
                        )

                    joint_name = mujoco.mj_id2name(
                        body.model,
                        mujoco.mjtObj.mjOBJ_JOINT,
                        joint_id,
                    )

                    print(f"\nTesting: {actuator}")

                    for control in CONTROLS:
                        for trial in range(1, TRIALS + 1):

                            result = run_trial(
                                body,
                                actuator,
                                joint_name,
                                control,
                            )

                            rows.append({
                                "segment": segment,
                                "joint": joint,
                                "side": side,
                                "actuator": actuator,
                                "joint_name": joint_name,
                                "control": control,
                                "trial": trial,
                                "initial_angle_rad": result["initial"],
                                "settled_angle_rad": result["settled"],
                                "final_angle_rad": result["final"],
                                "measurement_change_rad": result["change"],
                                "total_change_rad": result["total_change"],
                            })

                        print(
                            f"  Control {control:+.2f}: "
                            f"{TRIALS} trials completed"
                        )

        fields = [
            "segment",
            "joint",
            "side",
            "actuator",
            "joint_name",
            "control",
            "trial",
            "initial_angle_rad",
            "settled_angle_rad",
            "final_angle_rad",
            "measurement_change_rad",
            "total_change_rad",
        ]

        with OUTPUT.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fields,
            )
            writer.writeheader()
            writer.writerows(rows)

        print("\n=== TEST COMPLETED ===")
        print("Actuators tested:", 24)
        print("Trials per actuator/control:", TRIALS)
        print("Total measurements:", len(rows))
        print("Output:", OUTPUT.resolve())

    finally:
        body.close()


if __name__ == "__main__":
    main()