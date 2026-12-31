import mujoco
from body.mujoco_body import MujocoBody


def main():
    body = MujocoBody(mode="force", timestep_s=0.0001)
    model = body.model

    print("=" * 100)
    print("JOINT DYNAMICS INSPECTION")
    print("=" * 100)

    print(
        f"{'JOINT':28} "
        f"{'SPRING REF':12} "
        f"{'STIFFNESS':12} "
        f"{'DAMPING':12}"
    )

    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            j,
        )

        qpos_index = model.jnt_qposadr[j]
        spring_ref = model.qpos_spring[qpos_index]

        stiffness = model.jnt_stiffness[j]
        damping = model.dof_damping[model.jnt_dofadr[j]]

        print(
            f"{name:28} "
            f"{spring_ref:12.4f} "
            f"{stiffness:12.4f} "
            f"{damping:12.4f}"
        )


if __name__ == "__main__":
    main()