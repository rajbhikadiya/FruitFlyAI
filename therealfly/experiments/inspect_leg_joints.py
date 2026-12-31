from body.mujoco_body import MujocoBody

body = MujocoBody(
    mode="force",
    timestep_s=0.0001,
)

try:
    print("=" * 65)
    print("LEG JOINT INITIAL-POSE DIAGNOSTICS")
    print("=" * 65)

    print("\nLEG JOINT DEFINITIONS")
    print(
        f"{'ACTUATOR':30s} "
        f"{'DOF':10s} "
        f"{'REST':>9s} "
        f"{'RANGE':>22s} "
        f"{'CTRL RANGE':>22s}"
    )

    for joint in body.joints():
        name = joint.get("name", "")

        if not any(
            part in name.lower()
            for part in (
                "coxa",
                "femur",
                "tibia",
                "tarsus",
            )
        ):
            continue

        actuator = joint.get("actuator", name)
        actuator_id = body._act_index.get(actuator)

        if actuator_id is None:
            ctrl_range = "no actuator"
        else:
            low, high = body.model.actuator_ctrlrange[actuator_id]
            ctrl_range = f"[{low:.3f}, {high:.3f}]"

        print(
            f"{name:30s} "
            f"{joint.get('dof', '?'):10s} "
            f"{joint.get('rest', 0.0):9.3f} "
            f"{str(joint.get('range', '?')):>22s} "
            f"{ctrl_range:>22s}"
        )

    print("\nINITIAL QPOS")
    print(body.data.qpos)

    print("\nSIMULATE 0.02 SECONDS WITH ZERO ACTUATOR COMMANDS")

    zero_ctrl = {
        name: 0.0
        for name in body._act_index
    }

    body.set_ctrl(zero_ctrl)

    initial = body.state()
    print(
        f"t=0.0000s | height={initial['body_height']:.6f}"
        f" | pitch={initial['body_pitch']:.6f}"
        f" | contacts={initial['ncon']}"
    )

    for step in range(1, 201):
        body.set_ctrl(zero_ctrl)
        body.step(0.0001)

        if step % 50 == 0:
            state = body.state()
            print(
                f"t={step * 0.0001:.4f}s"
                f" | height={state['body_height']:.6f}"
                f" | pitch={state['body_pitch']:.6f}"
                f" | roll={state['body_roll']:.6f}"
                f" | contacts={state['ncon']}"
                f" | warnings={state['warnings']}"
            )

finally:
    body.close()