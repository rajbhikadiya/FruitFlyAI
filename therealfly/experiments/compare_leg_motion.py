from body.mujoco_body import MujocoBody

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
        if mode == "force":
            body.set_ctrl({
                name: 0.0
                for name in body._act_index
            })

        initial = body.state()["joint_angles"]

        steps = round(0.5 / body.timestep_s)

        for _ in range(steps):
            body.step(body.timestep_s)

        final_state = body.state()
        final = final_state["joint_angles"]

        print(f"\n=== {mode.upper()} MODE ===")
        print(f"Body height: {final_state['body_height']:.6f} cm")
        print(f"Body pitch:  {final_state['body_pitch']:.6f} rad")

        for name in JOINTS_TO_TRACK:
            if name in initial and name in final:
                change = final[name] - initial[name]

                print(
                    f"{name:25s} "
                    f"initial={initial[name]: .5f} rad  "
                    f"final={final[name]: .5f} rad  "
                    f"change={change: .5f} rad"
                )

    finally:
        body.close()


run_test("force")
run_test("position")