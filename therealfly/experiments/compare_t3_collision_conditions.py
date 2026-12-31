import csv
import json
from pathlib import Path

import mujoco

from body.mujoco_body import xml_path


# ==================================================
# CONFIGURATION
# ==================================================

TIMESTEP = 0.0001
DURATION = 0.070
REPORT_INTERVAL = 0.005

COXA_BODIES = [
    "coxa_T3_left",
    "coxa_T3_right",
]

ADHESION_ACTUATORS = {
    "adhere_claw_T1_left",
    "adhere_claw_T1_right",
    "adhere_claw_T2_left",
    "adhere_claw_T2_right",
    "adhere_claw_T3_left",
    "adhere_claw_T3_right",
}


# ==================================================
# EXPERIMENT CONDITIONS
# ==================================================

CONDITIONS = [
    {
        "label": "A_ORIGINAL",
        "description": "Original collisions",
        "exclusions": [],
    },
    {
        "label": "B_COXA_ABDOMEN",
        "description": "T3 coxa - abdomen_2 excluded",
        "exclusions": [
            ("coxa_T3_left", "abdomen_2"),
            ("coxa_T3_right", "abdomen_2"),
        ],
    },
    {
        "label": "C_FEMUR_ABDOMEN",
        "description": "T3 femur - abdomen_3 excluded",
        "exclusions": [
            ("femur_T3_left", "abdomen_3"),
            ("femur_T3_right", "abdomen_3"),
        ],
    },
]


# ==================================================
# CREATE MODEL
# ==================================================

def make_model(exclusions):

    spec = mujoco.MjSpec.from_file(
        str(xml_path(with_floor=True))
    )

    # Add temporary collision exclusions.
    # These changes exist only in this compiled model.
    for index, (body1, body2) in enumerate(exclusions):

        spec.add_exclude(
            name=f"temporary_exclusion_{index}_{body1}_{body2}",
            bodyname1=body1,
            bodyname2=body2,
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


# ==================================================
# RESET MODEL
# ==================================================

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

    # Match MujocoBody.reset():
    # wings return to spring references.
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


# ==================================================
# RUN ONE CONDITION
# ==================================================

def run_condition(condition):

    label = condition["label"]
    exclusions = condition["exclusions"]

    model = make_model(exclusions)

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

    print("\n" + "=" * 55)
    print(condition["description"])
    print("=" * 55)

    print("Exclusions:", exclusions)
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
                "condition": label,
                "time_s": step * TIMESTEP,
                "contacts": int(data.ncon),
            }

            for name in COXA_BODIES:

                qadr = qpos_addresses[name]
                dof = dof_addresses[name]

                angle = float(data.qpos[qadr])

                row[f"{name}_angle"] = angle

                row[f"{name}_velocity"] = float(
                    data.qvel[dof]
                )

                row[f"{name}_displacement"] = (
                    angle - initial_angles[name]
                )

            records.append(row)

            print(
                f"t={row['time_s']:.3f}s | "
                f"L={row['coxa_T3_left_displacement']:+.6f} rad | "
                f"R={row['coxa_T3_right_displacement']:+.6f} rad | "
                f"contacts={row['contacts']}"
            )

        if step < total_steps:

            mujoco.mj_step(
                model,
                data,
            )

    return {
        "condition": label,
        "description": condition["description"],
        "exclusions": exclusions,
        "records": records,
    }


# ==================================================
# FINAL COMPARISON
# ==================================================

def compare_conditions(results):

    original = results[0]

    print("\n")
    print("=" * 75)
    print("FINAL T3 COXA COMPARISON AT 0.070 SECONDS")
    print("=" * 75)

    print(
        f"{'Condition':<22}"
        f"{'Left displacement':>20}"
        f"{'Right displacement':>22}"
    )

    for result in results:

        final = result["records"][-1]

        left = final["coxa_T3_left_displacement"]
        right = final["coxa_T3_right_displacement"]

        print(
            f"{result['condition']:<22}"
            f"{left:>20.8f}"
            f"{right:>22.8f}"
        )

    print("\n=== ABSOLUTE DISPLACEMENT CHANGE ===")

    original_final = original["records"][-1]

    for result in results[1:]:

        final = result["records"][-1]

        print(f"\n{result['condition']}")

        for name in COXA_BODIES:

            original_value = original_final[
                f"{name}_displacement"
            ]

            test_value = final[
                f"{name}_displacement"
            ]

            print(f"  {name}")

            print(
                f"    Original: {original_value:+.8f} rad"
            )

            print(
                f"    Test:     {test_value:+.8f} rad"
            )

            if abs(original_value) > 1e-12:

                change = (
                    1.0
                    - abs(test_value) / abs(original_value)
                ) * 100.0

                print(
                    f"    Absolute displacement reduction: "
                    f"{change:+.2f}%"
                )

            else:

                print(
                    "    Percentage comparison unavailable."
                )


# ==================================================
# SAVE RESULTS
# ==================================================

def save_results(results):

    output_dir = Path("build")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        output_dir
        / "t3_collision_conditions.json"
    )

    csv_path = (
        output_dir
        / "t3_collision_conditions.csv"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "mujoco_version": mujoco.__version__,
                "timestep": TIMESTEP,
                "duration": DURATION,
                "results": results,
            },
            file,
            indent=2,
        )

    all_records = []

    for result in results:

        all_records.extend(
            result["records"]
        )

    if all_records:

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=all_records[0].keys(),
            )

            writer.writeheader()
            writer.writerows(all_records)

    print("\n=== SAVED FILES ===")
    print("JSON:", json_path)
    print("CSV: ", csv_path)


# ==================================================
# MAIN
# ==================================================

def main():

    print("MuJoCo:", mujoco.__version__)
    print("Timestep:", TIMESTEP)
    print("Duration:", DURATION)

    results = []

    for condition in CONDITIONS:

        result = run_condition(condition)

        results.append(result)

    compare_conditions(results)

    save_results(results)

    print("\n=== EXPERIMENT COMPLETE ===")
    print("Original XML was not modified.")
    print("Original calibration was not modified.")


if __name__ == "__main__":

    main()