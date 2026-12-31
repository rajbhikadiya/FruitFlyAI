import mujoco
import numpy as np

from body.mujoco_body import MujocoBody


TIMESTEP = 0.0001
DURATION = 0.070
REPORT_INTERVAL = 0.005

JOINT_NAMES = (
    "coxa_T3_left",
    "coxa_T3_right",
)

GEOM_NAMES = (
    "coxa_T3_left_collision",
    "coxa_T3_right_collision",
)


body = MujocoBody(
    mode="force",
    timestep_s=TIMESTEP,
)

try:
    model = body.model
    data = body.data

    # Find the T3 coxa joints.
    joint_ids = {}

    for name in JOINT_NAMES:
        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

        if joint_id < 0:
            raise RuntimeError(f"Joint not found: {name}")

        joint_ids[name] = joint_id

    # Find the T3 coxa collision geoms.
    geom_ids = {}

    for name in GEOM_NAMES:
        geom_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            name,
        )

        if geom_id < 0:
            raise RuntimeError(f"Geometry not found: {name}")

        geom_ids[name] = geom_id

    print("=== TARGETS ===")

    for name, joint_id in joint_ids.items():
        print(
            name,
            "joint ID:", joint_id,
            "qpos address:", int(model.jnt_qposadr[joint_id]),
            "dof address:", int(model.jnt_dofadr[joint_id]),
        )

    for name, geom_id in geom_ids.items():
        print(
            name,
            "geom ID:", geom_id,
            "contype:", int(model.geom_contype[geom_id]),
            "conaffinity:", int(model.geom_conaffinity[geom_id]),
        )

    # Save original collision settings.
    original_collision_settings = {}

    for geom_id in geom_ids.values():
        original_collision_settings[geom_id] = (
            int(model.geom_contype[geom_id]),
            int(model.geom_conaffinity[geom_id]),
        )

    def run_test(disable_coxa_collisions):
        # Restore the original collision settings first.
        for geom_id, settings in original_collision_settings.items():
            model.geom_contype[geom_id] = settings[0]
            model.geom_conaffinity[geom_id] = settings[1]

        # Disable both T3 coxa collision geoms for Test B.
        if disable_coxa_collisions:
            for geom_id in geom_ids.values():
                model.geom_contype[geom_id] = 0
                model.geom_conaffinity[geom_id] = 0

        body.reset()
        mujoco.mj_forward(model, data)

        results = []

        total_steps = round(DURATION / TIMESTEP)
        report_every = round(REPORT_INTERVAL / TIMESTEP)

        for step in range(total_steps + 1):
            if step % report_every == 0:
                row = {
                    "time": float(data.time),
                    "ncon": int(data.ncon),
                }

                for name, joint_id in joint_ids.items():
                    qpos = int(model.jnt_qposadr[joint_id])
                    dof = int(model.jnt_dofadr[joint_id])

                    row[name + "_angle"] = float(data.qpos[qpos])
                    row[name + "_velocity"] = float(data.qvel[dof])

                results.append(row)

            if step < total_steps:
                mujoco.mj_step(model, data)

        return results

    print("\n=== TEST A: ORIGINAL COLLISIONS ===")

    original_results = run_test(
        disable_coxa_collisions=False
    )

    print("\n=== TEST B: T3 COXA COLLISIONS DISABLED ===")

    modified_results = run_test(
        disable_coxa_collisions=True
    )

    # Restore the original collision settings.
    for geom_id, settings in original_collision_settings.items():
        model.geom_contype[geom_id] = settings[0]
        model.geom_conaffinity[geom_id] = settings[1]

    print("\n=== COMPARISON ===")

    for original, modified in zip(
        original_results,
        modified_results,
    ):
        print(f"\nTime: {original['time']:.3f} s")

        for name in JOINT_NAMES:
            original_angle = original[name + "_angle"]
            modified_angle = modified[name + "_angle"]

            original_velocity = original[name + "_velocity"]
            modified_velocity = modified[name + "_velocity"]

            print(f"\n{name}")
            print(
                f"  Original angle: {original_angle:+.6f}"
            )
            print(
                f"  Modified angle: {modified_angle:+.6f}"
            )
            print(
                f"  Original velocity: {original_velocity:+.6f}"
            )
            print(
                f"  Modified velocity: {modified_velocity:+.6f}"
            )
            print(
                f"  Angle difference: "
                f"{modified_angle - original_angle:+.6f}"
            )

        print(
            "\n  Original contacts:",
            original["ncon"],
        )
        print(
            "  Modified contacts:",
            modified["ncon"],
        )

    print("\nPASS: Both tests completed.")

finally:
    body.close()