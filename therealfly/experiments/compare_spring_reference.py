import csv
from pathlib import Path

import mujoco
from body.mujoco_body import MujocoBody


TARGETS = [
    "tibia_T2_left",
    "tibia_T2_right",
    "coxa_T3_left",
    "coxa_T3_right",
    "tibia_T1_left",
    "tibia_T1_right",
    "tarsus_T3_left",
    "tarsus_T3_right",
]

TIMESTEP = 0.0001
DURATION = 0.07

OUTPUT = Path("build/spring_reference_comparison.csv")


def find_joint(model, name):
    for j in range(model.njnt):
        if mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            j,
        ) == name:
            return j

    raise ValueError(f"Joint not found: {name}")


def find_actuator(model, joint_id):
    for a in range(model.nu):
        if (
            model.actuator_trntype[a]
            == mujoco.mjtTrn.mjTRN_JOINT
            and int(model.actuator_trnid[a, 0]) == joint_id
        ):
            return a

    return None


def run_condition(body, joint_id, actuator_id, start_angle, steps):

    body.reset()

    model = body.model
    data = body.data

    qpos_id = int(model.jnt_qposadr[joint_id])
    qvel_id = int(model.jnt_dofadr[joint_id])

    data.qpos[qpos_id] = start_angle
    data.qvel[:] = 0.0

    mujoco.mj_forward(model, data)

    initial = float(data.qpos[qpos_id])

    actuator_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        actuator_id,
    )

    for _ in range(steps):
        body.set_ctrl({actuator_name: 0.0})
        mujoco.mj_step(model, data)

    final = float(data.qpos[qpos_id])

    return {
        "initial": initial,
        "final": final,
        "change": final - initial,
        "final_velocity": float(data.qvel[qvel_id]),
        "actuator_force": float(data.actuator_force[actuator_id]),
    }


def main():

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    body = MujocoBody(
        mode="force",
        timestep_s=TIMESTEP,
    )

    rows = []

    try:
        model = body.model
        steps = round(DURATION / model.opt.timestep)

        print("=== SPRING REFERENCE COMPARISON ===")
        print("Duration:", DURATION, "seconds")

        for name in TARGETS:

            joint_id = find_joint(model, name)
            actuator_id = find_actuator(model, joint_id)

            if actuator_id is None:
                raise ValueError(f"No actuator found for {name}")

            qpos_id = int(model.jnt_qposadr[joint_id])

            spring_reference = float(
                model.qpos_spring[qpos_id]
            )

            conditions = {
                "zero_angle": 0.0,
                "spring_reference": spring_reference,
            }

            print(f"\n{name}")
            print("Spring reference:", spring_reference)

            for condition, start_angle in conditions.items():

                result = run_condition(
                    body,
                    joint_id,
                    actuator_id,
                    start_angle,
                    steps,
                )

                print(
                    f"  {condition}: "
                    f"movement={result['change']:+.6f} rad, "
                    f"final velocity={result['final_velocity']:+.6f} rad/s, "
                    f"actuator force={result['actuator_force']:+.6f}"
                )

                rows.append({
                    "joint": name,
                    "condition": condition,
                    "start_angle_rad": result["initial"],
                    "spring_reference_rad": spring_reference,
                    "final_angle_rad": result["final"],
                    "movement_rad": result["change"],
                    "final_velocity_rad_s": result["final_velocity"],
                    "final_actuator_force": result["actuator_force"],
                    "duration_s": DURATION,
                })

        fields = list(rows[0].keys())

        with OUTPUT.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        print("\n=== COMPLETED ===")
        print("Measurements:", len(rows))
        print("Saved:", OUTPUT.resolve())

    finally:
        body.close()


if __name__ == "__main__":
    main()