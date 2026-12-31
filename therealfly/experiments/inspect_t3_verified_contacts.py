
import mujoco
import numpy as np

from body.mujoco_body import MujocoBody


DT = 0.0001
DURATION = 0.070
SAMPLE_INTERVAL = 0.005

CONTACT_TYPES = {
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC),
}


def get_name(model, obj_type, object_id):
    return mujoco.mj_id2name(model, obj_type, object_id) or str(object_id)


def main():
    body = MujocoBody(mode="force", timestep_s=DT)

    try:
        model = body.model
        data = body.data

        # Reset to the original initial state.
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        else:
            mujoco.mj_resetData(model, data)

        # Restore wing spring references.
        for j in range(model.njnt):
            name = get_name(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                j,
            )

            if name.startswith("wing_"):
                qadr = int(model.jnt_qposadr[j])
                data.qpos[qadr] = model.qpos_spring[qadr]

        # Reproduce the established zero-control setup.
        controls = {}

        for i in range(model.nu):
            name = get_name(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                i,
            )

            if name.startswith((
                "coxa_", "femur_", "tibia_", "tarsus_",
                "adhere_claw_",
            )):
                controls[name] = 0.0

            elif int(model.actuator_trntype[i]) == int(
                mujoco.mjtTrn.mjTRN_JOINT
            ):
                joint_id = int(model.actuator_trnid[i, 0])
                qadr = int(model.jnt_qposadr[joint_id])
                controls[name] = float(data.qpos[qadr])

        for i in range(model.nu):
            name = get_name(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                i,
            )
            data.ctrl[i] = controls.get(name, 0.0)

        mujoco.mj_forward(model, data)

        target_joints = [
            "coxa_T3_left",
            "coxa_T3_right",
        ]

        target_dofs = {}

        for name in target_joints:
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            if joint_id < 0:
                raise RuntimeError(f"Joint not found: {name}")

            target_dofs[name] = int(model.jnt_dofadr[joint_id])

        steps = round(DURATION / DT)
        sample_steps = round(SAMPLE_INTERVAL / DT)

        print("=== VERIFIED T3 CONTACT DIAGNOSTIC ===")
        print("MuJoCo:", mujoco.__version__)
        print("Timestep:", DT)
        print("Duration:", DURATION)

        for step in range(steps + 1):
            if step % sample_steps == 0:
                print(f"\nTIME: {data.time:.3f} s")

                for joint_name, dof in target_dofs.items():
                    contributions = []

                    for row in range(data.nefc):
                        constraint_type = int(data.efc_type[row])

                        if constraint_type not in CONTACT_TYPES:
                            continue

                        contact_id = int(data.efc_id[row])

                        if not (0 <= contact_id < data.ncon):
                            continue

                        contact = data.contact[contact_id]

                        geom1 = get_name(
                            model,
                            mujoco.mjtObj.mjOBJ_GEOM,
                            int(contact.geom1),
                        )
                        geom2 = get_name(
                            model,
                            mujoco.mjtObj.mjOBJ_GEOM,
                            int(contact.geom2),
                        )

                        pair = f"{geom1} <-> {geom2}"

                        row_start = int(data.efc_J_rowadr[row])
                        row_count = int(data.efc_J_rownnz[row])

                        contribution = 0.0

                        for k in range(row_start, row_start + row_count):
                            if int(data.efc_J_colind[k]) == dof:
                                contribution += (
                                    float(data.efc_J[k])
                                    * float(data.efc_force[row])
                                )

                        if abs(contribution) > 1e-10:
                            contributions.append(
                                (
                                    pair,
                                    constraint_type,
                                    contribution,
                                )
                            )

                    print(f"\n  {joint_name}:")

                    if not contributions:
                        print("    No contact-row contribution found.")
                    else:
                        for pair, ctype, value in contributions:
                            print(
                                f"    type={ctype} "
                                f"{pair}: {value:+.8f} N.m"
                            )

            if step < steps:
                mujoco.mj_step(model, data)

        print("\nDiagnostic completed.")

    finally:
        body.close()


if __name__ == "__main__":
    main()
