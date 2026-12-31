from body.mujoco_body import MujocoBody

DURATION_S = 0.5

# Initial experimental controller gains.
# These are starting values for testing, not validated biological parameters.
KP = 2.0
KD = 0.05


def clamp(value, low, high):
    return max(low, min(high, value))


def run_test():
    body = MujocoBody(mode="force", strict=False)

    try:
        joint_definitions = list(body.joints())

        # Control only leg joints with an associated actuator.
        leg_joints = [
            joint
            for joint in joint_definitions
            if joint.get("leg") and joint.get("actuator")
        ]

        if not leg_joints:
            raise RuntimeError(
                "No leg joints with actuators were found. "
                "Inspect body.joints() before continuing."
            )

        initial = body.state()

        print("=== FORCE MODE WITH JOINT SUPPORT ===")
        print(f"Leg joints found: {len(leg_joints)}")
        print(f"Initial height: {initial['body_height']:.6f} cm")
        print(f"Initial pitch:  {initial['body_pitch']:.6f} rad")

        steps = round(DURATION_S / body.timestep_s)

        for step in range(steps):
            state = body.state()
            angles = state["joint_angles"]
            velocities = state["joint_velocities"]

            controls = {}

            for joint in leg_joints:
                name = joint["name"]
                actuator = joint["actuator"]

                # Skip joints whose state is not available.
                if name not in angles:
                    continue

                angle = angles[name]
                velocity = velocities.get(name, 0.0)

                # Return the joint toward its model-defined rest angle.
                target = joint["rest"]
                error = target - angle

                command = KP * error - KD * velocity

                # Force-mode commands are limited to [-1, 1].
                command = clamp(command, -1.0, 1.0)

                controls[actuator] = command

            # Keep non-leg actuators at zero for this experiment.
            for actuator in body._act_index:
                controls.setdefault(actuator, 0.0)

            body.set_ctrl(controls)
            body.step(body.timestep_s)

        final = body.state()

        print("\n=== RESULTS ===")
        print(f"Simulated time: {steps * body.timestep_s:.4f} s")
        print(f"Final height:   {final['body_height']:.6f} cm")
        print(
            f"Height change:  "
            f"{final['body_height'] - initial['body_height']:+.6f} cm"
        )
        print(f"Final pitch:    {final['body_pitch']:.6f} rad")
        print(f"Final roll:     {final['body_roll']:.6f} rad")
        print(f"Final velocity: {final['forward_velocity']:.6f} cm/s")
        print(f"Final contacts: {final['ncon']}")
        print(f"Warnings:       {final['warnings']}")

        print("\nTracked leg-joint angles:")

        final_angles = final["joint_angles"]

        for name in [
            "coxa_T1_left",
            "femur_T1_left",
            "tibia_T1_left",
            "tarsus_T1_left",
            "coxa_T2_left",
            "femur_T2_left",
            "tibia_T2_left",
            "tarsus_T2_left",
        ]:
            if name in final_angles:
                print(f"{name:25s} {final_angles[name]: .5f} rad")

    finally:
        body.close()


if __name__ == "__main__":
    run_test()