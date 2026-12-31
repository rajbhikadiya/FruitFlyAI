import mujoco
from body.mujoco_body import MujocoBody


body = MujocoBody(mode="force", timestep_s=0.0001)

try:
    model = body.model
    data = body.data

    targets = (
        "tibia_T2",
        "coxa_T3",
        "tibia_T1",
        "tarsus_T3",
    )

    print("=== CONSTRAINT INFORMATION ===")

    for step in range(701):
        if step in (0, 50, 150, 350, 700):
            print(f"\n--- Time: {data.time:.4f} s ---")
            print("Number of constraints:", data.nefc)

            for i in range(data.nefc):
                force = float(data.efc_force[i])

                if abs(force) < 1e-8:
                    continue

                constraint_type = int(data.efc_type[i])
                constraint_id = int(data.efc_id[i])

                print(
                    f"Constraint {i}: "
                    f"type={constraint_type}, "
                    f"id={constraint_id}, "
                    f"force={force:+.6f}"
                )

            print("\nJoint generalized forces:")

            for j in range(model.njnt):
                name = mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    j,
                )

                if not name or not any(
                    target in name for target in targets
                ):
                    continue

                dof = int(model.jnt_dofadr[j])

                print(
                    f"{name:20s} "
                    f"constraint={data.qfrc_constraint[dof]:+.6f} "
                    f"passive={data.qfrc_passive[dof]:+.6f} "
                    f"actuator={data.qfrc_actuator[dof]:+.6f}"
                )

        if step < 700:
            mujoco.mj_step(model, data)

finally:
    body.close()