from body.mujoco_body import MujocoBody

PHYSICS_DT = 0.0001
DURATION_S = 0.1
REPORT_INTERVAL_S = 0.02


def main():
    print("=" * 60)
    print("ZERO-CONTROL BODY STABILITY TEST")
    print("=" * 60)

    body = MujocoBody(mode="force", timestep_s=PHYSICS_DT)

    initial = body.state()

    print("\nInitial state:")
    print(f"Height: {initial['body_height']:.6f} cm")
    print(f"Pitch: {initial['body_pitch']:+.6f} rad")
    print(f"Roll: {initial['body_roll']:+.6f} rad")
    print(f"Forward velocity: {initial['forward_velocity']:+.6f} cm/s")
    print(f"Contacts: {initial['ncon']}")
    print(f"Warnings: {initial['warnings']}")

    # Explicitly command zero on every actuator.
    zero_controls = {
        name: 0.0 for name in body._act_index
    }
    body.set_ctrl(zero_controls)

    total_steps = round(DURATION_S / PHYSICS_DT)
    report_steps = round(REPORT_INTERVAL_S / PHYSICS_DT)

    for step in range(1, total_steps + 1):
        body.step(PHYSICS_DT)

        if step % report_steps == 0:
            state = body.state()

            print(
                f"\nTime: {state['time_s']:.3f} s | "
                f"Height: {state['body_height']:.6f} cm | "
                f"Pitch: {state['body_pitch']:+.6f} rad | "
                f"Roll: {state['body_roll']:+.6f} rad | "
                f"Velocity: {state['forward_velocity']:+.6f} cm/s | "
                f"Contacts: {state['ncon']} | "
                f"Warnings: {state['warnings']}"
            )

    final = body.state()

    print("\n" + "=" * 60)
    print("ZERO-CONTROL TEST SUMMARY")
    print("=" * 60)
    print(f"Initial height: {initial['body_height']:.6f} cm")
    print(f"Final height: {final['body_height']:.6f} cm")
    print(
        f"Height change: "
        f"{final['body_height'] - initial['body_height']:+.6f} cm"
    )
    print(f"Final pitch: {final['body_pitch']:+.6f} rad")
    print(f"Final roll: {final['body_roll']:+.6f} rad")
    print(f"Final contacts: {final['ncon']}")
    print(f"Final warnings: {final['warnings']}")
    print(f"Clipped commands: {body.n_clipped}")


if __name__ == "__main__":
    main()