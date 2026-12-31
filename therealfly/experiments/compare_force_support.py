from body.mujoco_body import MujocoBody

DURATION_S = 0.5

JOINTS_TO_TRACK = [
    "coxa_T1_left",
    "femur_T1_left",
    "tibia_T1_left",
    "tarsus_T1_left",
    "coxa_T2_left",
    "femur_T2_left",
    "tibia_T2_left",
    "tarsus_T2_left",
]


def run_test(mode):
    body = MujocoBody(mode=mode, strict=False)

    try:
        # Explicitly zero every actuator in force mode.
        if mode == "force":
            body.set_ctrl({
                name: 0.0
                for name in body._act_index
            })

        initial = body.state()
        initial_angles = initial["joint_angles"]

        steps = round(DURATION_S / body.timestep_s)

        for _ in range(steps):
            body.step(body.timestep_s)

        final = body.state()
        final_angles = final["joint_angles"]

        print(f"\n{'=' * 55}")
        print(f"MODE: {mode.upper()}")
        print(f"{'=' * 55}")

        print(f"Initial height: {initial['body_height']:.6f} cm")
        print(f"Final height:   {final['body_height']:.6f} cm")
        print(
            f"Height change:  "
            f"{final['body_height'] - initial['body_height']:+.6f} cm"
        )

        print(f"Initial pitch:  {initial['body_pitch']:.6f} rad")
        print(f"Final pitch:    {final['body_pitch']:.6f} rad")

        print(f"Final velocity: {final['forward_velocity']:.6f} cm/s")
        print(f"Final contacts: {final['ncon']}")
        print(f"Warnings:       {final['warnings']}")

        print("\nTracked leg-joint changes:")

        for name in JOINTS_TO_TRACK:
            if name in initial_angles and name in final_angles:
                change = final_angles[name] - initial_angles[name]

                print(
                    f"{name:25s} "
                    f"{initial_angles[name]: .5f} -> "
                    f"{final_angles[name]: .5f} rad "
                    f"(change {change:+.5f})"
                )

    finally:
        body.close()


if __name__ == "__main__":
    run_test("force")
    run_test("position")