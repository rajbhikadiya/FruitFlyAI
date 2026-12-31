import csv
from pathlib import Path

import mujoco

from body.mujoco_body import MujocoBody


TIMESTEP = 0.0001
DURATION = 0.070

SAMPLE_TIMES = {
    0.005,
    0.010,
    0.030,
    0.050,
    0.070,
}

TARGET_JOINTS = {
    "coxa_T3_left",
    "coxa_T3_right",
}

CONTACT_TYPES = {
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC),
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
}


def object_name(model, object_type, object_id):
    name = mujoco.mj_id2name(
        model,
        object_type,
        int(object_id),
    )
    return name or f"unnamed_{object_id}"


def describe_constraint(model, data, row):
    constraint_type = int(data.efc_type[row])
    object_id = int(data.efc_id[row])

    if constraint_type in CONTACT_TYPES:
        contact = data.contact[object_id]

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])

        description = (
            "CONTACT: "
            f"{object_name(model, mujoco.mjtObj.mjOBJ_BODY, body1)} "
            "<-> "
            f"{object_name(model, mujoco.mjtObj.mjOBJ_BODY, body2)}"
        )

    elif constraint_type == int(
        mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    ):
        description = (
            "JOINT_LIMIT: "
            + object_name(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                object_id,
            )
        )

    elif constraint_type == int(
        mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    ):
        description = f"FRICTION_DOF: id={object_id}"

    elif constraint_type == int(
        mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON
    ):
        description = f"FRICTION_TENDON: id={object_id}"

    elif constraint_type == int(
        mujoco.mjtConstraint.mjCNSTR_EQUALITY
    ):
        description = f"EQUALITY: id={object_id}"

    elif constraint_type == int(
        mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON
    ):
        description = f"TENDON_LIMIT: id={object_id}"

    else:
        description = (
            f"OTHER: type={constraint_type}, id={object_id}"
        )

    return constraint_type, object_id, description


def main():
    body = MujocoBody(
        mode="force",
        timestep_s=TIMESTEP,
    )

    try:
        model = body.model
        data = body.data

        joint_dofs = {}

        for name in TARGET_JOINTS:
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            if joint_id < 0:
                raise RuntimeError(f"Joint not found: {name}")

            joint_dofs[name] = int(
                model.jnt_dofadr[joint_id]
            )

        total_steps = round(DURATION / TIMESTEP)

        sample_steps = {
            round(time / TIMESTEP): time
            for time in SAMPLE_TIMES
        }

        output = []

        print("MuJoCo:", mujoco.__version__)
        print("\n=== CONSTRAINT SOURCE INSPECTION ===")

        for step in range(total_steps + 1):

            if step in sample_steps:
                time_s = sample_steps[step]

                print(f"\n=== TIME {time_s:.3f}s ===")
                print("Active constraint rows:", data.nefc)

                for joint_name, target_dof in joint_dofs.items():
                    print(f"\n{joint_name}")

                    matching_rows = 0

                    for row in range(data.nefc):

                        jac_start = int(data.efc_J_rowadr[row])
                        jac_count = int(data.efc_J_rownnz[row])

                        jac_indices = data.efc_J_colind[
                            jac_start:jac_start + jac_count
                        ]

                        jac_values = data.efc_J[
                            jac_start:jac_start + jac_count
                        ]

                        contribution = 0.0

                        for index, value in zip(
                            jac_indices,
                            jac_values,
                        ):
                            if int(index) == target_dof:
                                contribution = float(value)
                                break

                        if abs(contribution) < 1e-10:
                            continue

                        constraint_type, object_id, description = (
                            describe_constraint(
                                model,
                                data,
                                row,
                            )
                        )

                        force = float(data.efc_force[row])

                        generalized_contribution = (
                            contribution * force
                        )

                        matching_rows += 1

                        print(
                            f"  Row {row}: {description}\n"
                            f"    efc_type={constraint_type}, "
                            f"efc_id={object_id}\n"
                            f"    Jacobian={contribution:+.8f}\n"
                            f"    Constraint force={force:+.8f}\n"
                            f"    Generalized contribution="
                            f"{generalized_contribution:+.8f} N m"
                        )

                        output.append({
                            "time_s": time_s,
                            "joint": joint_name,
                            "row": row,
                            "constraint_type": constraint_type,
                            "object_id": object_id,
                            "description": description,
                            "jacobian": contribution,
                            "constraint_force": force,
                            "generalized_contribution": (
                                generalized_contribution
                            ),
                        })

                    if matching_rows == 0:
                        print("  No matching constraint rows.")

            if step < total_steps:
                mujoco.mj_step(model, data)

        output_path = (
            Path("build")
            / "t3_coxa_constraint_sources.csv"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            if output:
                writer = csv.DictWriter(
                    file,
                    fieldnames=output[0].keys(),
                )
                writer.writeheader()
                writer.writerows(output)

        print("\n=== RESULT ===")
        print("Saved:", output_path)
        print("Original model parameters were not modified.")

    finally:
        body.close()


if __name__ == "__main__":
    main()