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

DURATION = 0.07
SAMPLE_INTERVAL = 0.005

OUTPUT = Path("build/joint_force_trace.csv")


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
            model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
            and int(model.actuator_trnid[a, 0]) == joint_id
        ):
            return a

    return None


def main():

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    body = MujocoBody(
        mode="force",
        timestep_s=0.0001,
    )

    rows = []

    try:
        model = body.model
        data = body.data

        sample_steps = round(
            SAMPLE_INTERVAL / model.opt.timestep
        )

        total_steps = round(
            DURATION / model.opt.timestep
        )

        print("=== JOINT FORCE TRACE ===")

        for name in TARGETS:

            body.reset()

            joint_id = find_joint(model, name)
            actuator_id = find_actuator(model, joint_id)

            qpos_id = int(model.jnt_qposadr[joint_id])
            qvel_id = int(model.jnt_dofadr[joint_id])

            data.qpos[qpos_id] = float(
                model.qpos_spring[qpos_id]
            )

            data.qvel[:] = 0.0

            mujoco.mj_forward(model, data)

            actuator_name = (
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    actuator_id,
                )
                if actuator_id is not None
                else None
            )

            print(f"\n{name}")

            for step in range(total_steps + 1):

                if step % sample_steps == 0:

                    # Generalized force acting on this joint.
                    qfrc_actuator = float(
                        data.qfrc_actuator[qvel_id]
                    )

                    qfrc_passive = float(
                        data.qfrc_passive[qvel_id]
                    )

                    qfrc_spring = float(
                        data.qfrc_spring[qvel_id]
                    )

                    qfrc_constraint = float(
                        data.qfrc_constraint[qvel_id]
                    )

                    qfrc_applied = float(
                        data.qfrc_applied[qvel_id]
                    )

                    row = {
                        "joint": name,
                        "time_s": step * model.opt.timestep,
                        "angle_rad": float(data.qpos[qpos_id]),
                        "velocity_rad_s": float(data.qvel[qvel_id]),
                        "actuator_force": (
                            float(data.actuator_force[actuator_id])
                            if actuator_id is not None
                            else 0.0
                        ),
                        "generalized_actuator_force": qfrc_actuator,
                        "passive_force": qfrc_passive,
                        "spring_force": qfrc_spring,
                        "constraint_force": qfrc_constraint,
                        "applied_force": qfrc_applied,
                    }

                    rows.append(row)

                    print(
                        f"  t={row['time_s']:.3f}s "
                        f"angle={row['angle_rad']:+.4f} "
                        f"velocity={row['velocity_rad_s']:+.4f} "
                        f"spring={qfrc_spring:+.6f} "
                        f"passive={qfrc_passive:+.6f} "
                        f"constraint={qfrc_constraint:+.6f}"
                    )

                if step < total_steps:
                    body.set_ctrl({actuator_name: 0.0})
                    mujoco.mj_step(model, data)

        with OUTPUT.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            fields = list(rows[0].keys())

            writer = csv.DictWriter(
                file,
                fieldnames=fields,
            )

            writer.writeheader()
            writer.writerows(rows)

        print("\n=== COMPLETED ===")
        print("Samples:", len(rows))
        print("Output:", OUTPUT.resolve())

    finally:
        body.close()


if __name__ == "__main__":
    main()