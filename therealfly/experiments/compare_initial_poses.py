import mujoco
from body.mujoco_body import MujocoBody

PHYSICS_DT = 0.0001
DURATION_S = 0.1


def run_test(use_spring_pose):
    body = MujocoBody(
        mode="force",
        timestep_s=PHYSICS_DT,
    )

    model = body.model
    data = body.data

    # Start from the normal model reset pose.
    body.reset()

    # Optionally set leg hinge angles to their spring references.
    if use_spring_pose:
        for j in range(model.njnt):
            if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                continue

            name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                j,
            )

            if name and any(
                name.startswith(prefix)
                for prefix in (
                    "coxa_",
                    "femur_",
                    "tibia_",
                    "tarsus",
                )
            ):
                qpos_index = model.jnt_qposadr[j]
                data.qpos[qpos_index] = model.qpos_spring[qpos_index]

        mujoco.mj_forward(model, data)

    # Explicitly set every actuator command to zero.
    body.set_ctrl({
        name: 0.0
        for name in body._act_index
    })

    initial = body.state()

    steps = round(DURATION_S / PHYSICS_DT)

    for _ in range(steps):
        body.step(PHYSICS_DT)

    final = body.state()

    return {
        "initial_height": initial["body_height"],
        "final_height": final["body_height"],
        "height_change": (
            final["body_height"] - initial["body_height"]
        ),
        "final_pitch": final["body_pitch"],
        "final_roll": final["body_roll"],
        "final_velocity": final["forward_velocity"],
        "final_contacts": final["ncon"],
        "final_warnings": final["warnings"],
    }


def main():
    print("=" * 65)
    print("INITIAL-POSE COMPARISON")
    print("=" * 65)

    for spring_pose in (False, True):
        label = (
            "SPRING-REFERENCE LEG POSE"
            if spring_pose
            else "ORIGINAL RESET POSE"
        )

        print(f"\nRunning: {label}")
        result = run_test(spring_pose)

        for key, value in result.items():
            if isinstance(value, float):
                print(f"  {key}: {value:+.6f}")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()