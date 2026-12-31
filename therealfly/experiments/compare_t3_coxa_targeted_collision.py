import json
from pathlib import Path

import mujoco

from body.mujoco_body import xml_path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TIMESTEP = 0.0001
DURATION = 0.070
REPORT_INTERVAL = 0.005

COXA_BODIES = [
    "coxa_T3_left",
    "coxa_T3_right",
]

ABDOMEN_BODY = "abdomen_2"

ADHESION_ACTUATORS = {
    "adhere_claw_T1_left",
    "adhere_claw_T1_right",
    "adhere_claw_T2_left",
    "adhere_claw_T2_right",
    "adhere_claw_T3_left",
    "adhere_claw_T3_right",
}


# --------------------------------------------------
# CREATE MODEL
# --------------------------------------------------

def make_model(exclude_target_collisions):

    spec = mujoco.MjSpec.from_file(
        str(xml_path(with_floor=True))
    )

    # Add only the two targeted body-pair exclusions.
    if exclude_target_collisions:

        for coxa_body in COXA_BODIES:

            spec.add_exclude(
                name=f"temporary_{coxa_body}_abdomen_2",
                bodyname1=coxa_body,
                bodyname2=ABDOMEN_BODY,
                info="Temporary diagnostic exclusion",
            )

    # Match the project's native actuator filter settings.
    for actuator in spec.actuators:

        name = actuator.name or ""

        actuator.dyntype = mujoco.mjtDyn.mjDYN_FILTER

        actuator.dynprm[0] = (
            0.007
            if name in ADHESION_ACTUATORS
            else 0.010
        )

    model = spec.compile()

    model.opt.timestep = TIMESTEP

    if model.nu != 78 or model.na != 78:

        raise RuntimeError(
            f"Unexpected model dimensions: "
            f"nu={model.nu}, na={model.na}"
        )

    return model


# --------------------------------------------------
# RESET MODEL
# --------------------------------------------------

def reset_model(model, data):

    if model.nkey:

        mujoco.mj_resetDataKeyframe(
            model,
            data,
            0,
        )

    else:

        mujoco.mj_resetData(
            model,
            data,
        )

    # Match MujocoBody.reset(): wings return to spring references.
    for joint_id in range(model.njnt):

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_id,
        ) or ""

        if name.startswith("wing"):

            qadr = int(model.jnt_qposadr[joint_id])

            data.qpos[qadr] = model.qpos_spring[qadr]

    # Match force-mode rest controls.
    for actuator_id in range(model.nu):

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_id,
        ) or ""

        data.ctrl[actuator_id] = 0.0

        if int(model.actuator_trntype[actuator_id]) == int(
            mujoco.mjtTrn.mjTRN_JOINT
        ):

            is_leg_or_adhesion = name.startswith(
                (
                    "coxa_",
                    "femur_",
                    "tibia_",
                    "tarsus_",
                    "adhere_claw_",
                )
            )

            if not is_leg_or_adhesion:

                joint_id = int(
                    model.actuator_trnid[actuator_id, 0]
                )

                qadr = int(
                    model.jnt_qposadr[joint_id]
                )

                data.ctrl[actuator_id] = data.qpos[qadr]

    mujoco.mj_forward(model, data)


# --------------------------------------------------
# RUN ONE CONDITION
# --------------------------------------------------

def run_condition(label, exclude_target_collisions):

    model = make_model(exclude_target_collisions)

    data = mujoco.MjData(model)

    reset_model(model, data)

    qpos_addresses = {}
    dof_addresses = {}
    initial_angles = {}

    for name in COXA_BODIES:

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

        if joint_id < 0:

            raise RuntimeError(
                f"Joint not found: {name}"
            )

        qpos_addresses[name] = int(
            model.jnt_qposadr[joint_id]
        )

        dof_addresses[name] = int(
            model.jnt_dofadr[joint_id]
        )

        initial_angles[name] = float(
            data.qpos[qpos_addresses[name]]
        )

    print(f"\n=== {label} ===")

    print(
        "Target exclusion enabled:",
        exclude_target_collisions,
    )

    print("Initial contacts:", data.ncon)

    records = []

    total_steps = round(
        DURATION / TIMESTEP
    )

    report_steps = round(
        REPORT_INTERVAL / TIMESTEP
    )

    for step in range(total_steps + 1):

        if step % report_steps == 0:

            row = {
                "time_s": step * TIMESTEP,
                "contacts": int(data.ncon),
            }

            for name in COXA_BODIES:

                qadr = qpos_addresses[name]

                dof = dof_addresses[name]

                row[f"{name}_angle"] = float(
                    data.qpos[qadr]
                )

                row[f"{name}_velocity"] = float(
                    data.qvel[dof]
                )

                row[f"{name}_displacement"] = (
                    float(data.qpos[qadr])
                    - initial_angles[name]
                )

            records.append(row)

            print(
                f"t={row['time_s']:.3f}s | "
                f"L disp={row['coxa_T3_left_displacement']:+.6f} | "
                f"R disp={row['coxa_T3_right_displacement']:+.6f} | "
                f"contacts={row['contacts']}"
            )

        if step < total_steps:

            mujoco.mj_step(
                model,
                data,
            )

    return {
        "condition": label,
        "records": records,
    }


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("MuJoCo:", mujoco.__version__)

    print("Timestep:", TIMESTEP)

    print("Duration:", DURATION)

    original = run_condition(
        "A - ORIGINAL COLLISIONS",
        False,
    )

    targeted = run_condition(
        "B - T3 COXA / ABDOMEN 2 EXCLUDED",
        True,
    )

    # Save results.
    output_dir = Path("build")

    output_dir.mkdir(
        exist_ok=True
    )

    output_path = (
        output_dir
        / "t3_coxa_targeted_collision_results.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "original": original,
                "targeted": targeted,
            },
            file,
            indent=2,
        )

    # Final comparison.
    print("\n=== FINAL COMPARISON ===")

    for name in COXA_BODIES:

        original_value = original["records"][-1][
            f"{name}_displacement"
        ]

        targeted_value = targeted["records"][-1][
            f"{name}_displacement"
        ]

        print(f"\n{name}")

        print(
            f"Original: {original_value:+.8f} rad"
        )

        print(
            f"Targeted: {targeted_value:+.8f} rad"
        )

        if abs(original_value) > 1e-12:

            reduction = (
                1.0
                - abs(targeted_value)
                / abs(original_value)
            ) * 100.0

            print(
                f"Absolute displacement reduction: "
                f"{reduction:.2f}%"
            )

    print("\nSaved:", output_path)

    print("Original XML was not modified.")


if __name__ == "__main__":

    main()