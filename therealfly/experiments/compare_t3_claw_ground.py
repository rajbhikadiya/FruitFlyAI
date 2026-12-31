
import json
from pathlib import Path

import mujoco
import numpy as np

from body.mujoco_body import MujocoBody


DT = 0.0001
DURATION = 0.070

OUTPUT_DIR = Path("build")
OUTPUT_JSON = OUTPUT_DIR / "t3_claw_ground_comparison.json"
OUTPUT_CSV = OUTPUT_DIR / "t3_claw_ground_comparison.csv"

TARGET_JOINTS = [
    "coxa_T3_left",
    "coxa_T3_right",
]

CLAW_GEOM_NAMES = [
    "tarsal_claw_T3_left_collision",
    "tarsal_claw_T3_right_collision",
]


def object_name(model, object_type, object_id):
    name = mujoco.mj_id2name(
        model,
        object_type,
        object_id,
    )
    return name or str(object_id)


def reset_body(body):
    model = body.model
    data = body.data

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)

    # Restore wing spring references.
    for j in range(model.njnt):
        name = object_name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            j,
        )

        if name.startswith("wing_"):
            qadr = int(model.jnt_qposadr[j])
            data.qpos[qadr] = model.qpos_spring[qadr]

    # Reproduce the established rest-control setup.
    for i in range(model.nu):
        name = object_name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            i,
        )

        if name.startswith((
            "coxa_", "femur_", "tibia_",
            "tarsus_", "adhere_claw_",
        )):
            data.ctrl[i] = 0.0

        elif int(model.actuator_trntype[i]) == int(
            mujoco.mjtTrn.mjTRN_JOINT
        ):
            joint_id = int(model.actuator_trnid[i, 0])
            qadr = int(model.jnt_qposadr[joint_id])
            data.ctrl[i] = float(data.qpos[qadr])

    mujoco.mj_forward(model, data)


def disable_t3_claw_floor_collisions(model):
    floor_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "floor",
    )

    if floor_id < 0:
        raise RuntimeError("Floor geometry not found.")

    claw_ids = {}

    for name in CLAW_GEOM_NAMES:
        geom_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            name,
        )

        if geom_id < 0:
            raise RuntimeError(f"Claw geometry not found: {name}")

        claw_ids[name] = geom_id

    # Save original collision masks for restoration.
    original = {
        name: (
            int(model.geom_contype[geom_id]),
            int(model.geom_conaffinity[geom_id]),
        )
        for name, geom_id in claw_ids.items()
    }

    # Temporarily disable only collisions between the
    # selected T3 claw geoms and the floor.
    for name, geom_id in claw_ids.items():
        model.geom_contype[geom_id] = 0
        model.geom_conaffinity[geom_id] = 0

    return floor_id, claw_ids, original


def collect_metrics(body, condition):
    model = body.model
    data = body.data

    joint_ids = {}

    for name in TARGET_JOINTS:
        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

        if joint_id < 0:
            raise RuntimeError(f"Joint not found: {name}")

        joint_ids[name] = joint_id

    initial_angles = {}

    for name, joint_id in joint_ids.items():
        qadr = int(model.jnt_qposadr[joint_id])
        initial_angles[name] = float(data.qpos[qadr])

    records = []

    steps = round(DURATION / DT)

    for step in range(steps + 1):
        if step % 100 == 0 or step == steps:
            record = {
                "condition": condition,
                "time_s": float(data.time),
                "body_height": float(body.state()["body_height"]),
                "ncon": int(data.ncon),
                "joints": {},
            }

            for name, joint_id in joint_ids.items():
                qadr = int(model.jnt_qposadr[joint_id])
                dof = int(model.jnt_dofadr[joint_id])

                angle = float(data.qpos[qadr])

                record["joints"][name] = {
                    "angle": angle,
                    "displacement": angle - initial_angles[name],
                    "velocity": float(data.qvel[dof]),
                    "passive_force": float(data.qfrc_passive[dof]),
                    "constraint_force": float(
                        data.qfrc_constraint[dof]
                    ),
                }

            records.append(record)

        if step < steps:
            mujoco.mj_step(model, data)

    return records


def run_condition(condition, disable_claws=False):
    body = MujocoBody(
        mode="force",
        timestep_s=DT,
    )

    try:
        model = body.model

        reset_body(body)

        if disable_claws:
            floor_id, claw_ids, original = (
                disable_t3_claw_floor_collisions(model)
            )

            mujoco.mj_forward(model, body.data)

            print("\nTemporarily disabled claw collision masks:")
            for name, geom_id in claw_ids.items():
                print(
                    name,
                    "geom id:", geom_id,
                    "original masks:", original[name],
                )

            print("Floor geom id:", floor_id)

        return collect_metrics(body, condition)

    finally:
        body.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== T3 CLAW-GROUND COLLISION COMPARISON ===")
    print("MuJoCo:", mujoco.__version__)
    print("Timestep:", DT)
    print("Duration:", DURATION)

    original = run_condition(
        "A_original",
        disable_claws=False,
    )

    modified = run_condition(
        "B_t3_claw_floor_disabled",
        disable_claws=True,
    )

    results = original + modified

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    import csv

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "condition",
                "time_s",
                "body_height",
                "ncon",
                "joint",
                "angle",
                "displacement",
                "velocity",
                "passive_force",
                "constraint_force",
            ],
        )

        writer.writeheader()

        for record in results:
            for joint_name, values in record["joints"].items():
                writer.writerow({
                    "condition": record["condition"],
                    "time_s": record["time_s"],
                    "body_height": record["body_height"],
                    "ncon": record["ncon"],
                    "joint": joint_name,
                    **values,
                })

    print("\n=== FINAL COMPARISON AT 0.070 s ===")

    for joint_name in TARGET_JOINTS:
        a = original[-1]["joints"][joint_name]
        b = modified[-1]["joints"][joint_name]

        reduction = (
            (abs(a["displacement"]) - abs(b["displacement"]))
            / max(abs(a["displacement"]), 1e-12)
        ) * 100.0

        print(f"\n{joint_name}")
        print(
            "Original displacement:",
            f"{a['displacement']:+.8f} rad",
        )
        print(
            "Claw-floor disabled:",
            f"{b['displacement']:+.8f} rad",
        )
        print(
            "Absolute drift reduction:",
            f"{reduction:+.2f}%",
        )

        print(
            "Original velocity:",
            f"{a['velocity']:+.8f} rad/s",
        )
        print(
            "Modified velocity:",
            f"{b['velocity']:+.8f} rad/s",
        )

    print("\nOutput files:")
    print(OUTPUT_JSON.resolve())
    print(OUTPUT_CSV.resolve())

    print("\nOriginal model files were not modified.")


if __name__ == "__main__":
    main()
