import mujoco
from body.mujoco_body import MujocoBody


def main():
    body = MujocoBody(mode="force", timestep_s=0.0001)
    model = body.model
    data = body.data

    print("=" * 100)
    print("FRONT FEMUR ACTUATOR AND PASSIVE DYNAMICS INSPECTION")
    print("=" * 100)

    target_joints = {
        "femur_T1_left",
        "femur_T1_right",
    }

    joint_ids = {}

    for j in range(model.njnt):
        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            j,
        )

        if name in target_joints:
            joint_ids[name] = j

    for name in sorted(target_joints):
        if name not in joint_ids:
            print(f"\nJoint not found: {name}")
            continue

        j = joint_ids[name]
        qpos_index = int(model.jnt_qposadr[j])
        dof_index = int(model.jnt_dofadr[j])

        print(f"\nJOINT: {name}")
        print("-" * 70)
        print("Initial angle:", float(data.qpos[qpos_index]))
        print("Spring reference:", float(model.qpos_spring[qpos_index]))
        print("Joint stiffness:", float(model.jnt_stiffness[j]))
        print("Joint damping:", float(model.dof_damping[dof_index]))
        print("Joint friction loss:", float(model.dof_frictionloss[dof_index]))
        print("Joint limited:", bool(model.jnt_limited[j]))
        print("Joint range:", model.jnt_range[j].tolist())

        print("\nActuators associated with this joint:")

        found = False

        for actuator_id in range(model.nu):
            actuator_name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_id,
            )

            transmission_type = int(model.actuator_trntype[actuator_id])

            if transmission_type != int(mujoco.mjtTrn.mjTRN_JOINT):
                continue

            transmitted_joint = int(
                model.actuator_trnid[actuator_id, 0]
            )

            if transmitted_joint != j:
                continue

            found = True

            print(f"  Name: {actuator_name}")
            print("  Current control:", float(data.ctrl[actuator_id]))
            print("  Gain parameters:", model.actuator_gainprm[actuator_id, :3].tolist())
            print("  Bias parameters:", model.actuator_biasprm[actuator_id, :3].tolist())
            print("  Control limited:", bool(model.actuator_ctrllimited[actuator_id]))
            print("  Control range:", model.actuator_ctrlrange[actuator_id].tolist())
            print("  Force limited:", bool(model.actuator_forcelimited[actuator_id]))
            print("  Force range:", model.actuator_forcerange[actuator_id].tolist())

        if not found:
            print("  No direct joint-transmission actuator found.")

    print("\n" + "=" * 100)
    print("Inspection complete. No model parameters were changed.")
    print("=" * 100)


if __name__ == "__main__":
    main()
