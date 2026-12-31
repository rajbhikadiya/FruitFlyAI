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


def main():
    body = MujocoBody(
        mode="force",
        timestep_s=0.0001,
    )

    try:
        model = body.model
        data = body.data

        print("=== JOINT DRIFT INVESTIGATION ===")

        for name in TARGETS:
            joint_id = None

            for j in range(model.njnt):
                joint_name = mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    j,
                )

                if joint_name == name:
                    joint_id = j
                    break

            if joint_id is None:
                print("Joint not found:", name)
                continue

            qpos_id = int(model.jnt_qposadr[joint_id])
            qvel_id = int(model.jnt_dofadr[joint_id])

            print(f"\n{name}")
            print("  Joint type:", int(model.jnt_type[joint_id]))
            print("  Initial angle:", float(data.qpos[qpos_id]))
            print("  Spring reference:", float(model.qpos_spring[qpos_id]))
            print("  Initial velocity:", float(data.qvel[qvel_id]))
            print("  Stiffness:", float(model.jnt_stiffness[joint_id]))
            print("  Damping:", float(model.dof_damping[qvel_id]))
            print("  Friction loss:", float(model.dof_frictionloss[qvel_id]))

            for a in range(model.nu):
                if (
                    model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                    and int(model.actuator_trnid[a, 0]) == joint_id
                ):
                    actuator_name = mujoco.mj_id2name(
                        model,
                        mujoco.mjtObj.mjOBJ_ACTUATOR,
                        a,
                    )

                    print("  Actuator:", actuator_name)
                    print(
                        "  Control range:",
                        model.actuator_ctrlrange[a].tolist(),
                    )
                    print(
                        "  Force range:",
                        model.actuator_forcerange[a].tolist(),
                    )

    finally:
        body.close()


if __name__ == "__main__":
    main()