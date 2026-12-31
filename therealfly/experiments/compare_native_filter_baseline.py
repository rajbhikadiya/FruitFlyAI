import mujoco

from body.mujoco_body import MujocoBody

DURATION = 0.2
REPORT_INTERVAL = 0.05
DT = 0.0001


def run_test():
    body = MujocoBody(
        mode="force",
        timestep_s=DT,
        with_floor=True,
    )

    try:
        body.reset()

        # Explicitly set every actuator command to zero.
        body.set_ctrl({
            name: 0.0
            for name in body._act_index
        })

        print("\nNATIVE-FILTER ZERO-CONTROL BASELINE")
        print("----------------------------------")
        print("Duration:", DURATION, "seconds")
        print("Timestep:", body.model.opt.timestep, "seconds")
        print("Activation states:", body.model.na)

        initial = body.state()
        print(
            f"Initial: height={initial['body_height']:.6f} cm, "
            f"pitch={initial['body_pitch']:.6f} rad, "
            f"contacts={initial['ncon']}"
        )

        total_steps = round(DURATION / body.model.opt.timestep)
        report_every = round(
            REPORT_INTERVAL / body.model.opt.timestep
        )

        for step in range(1, total_steps + 1):
            mujoco.mj_step(body.model, body.data)

            if step % report_every == 0:
                state = body.state()
                print(
                    f"t={body.data.time:.2f}s | "
                    f"height={state['body_height']:.6f} cm | "
                    f"velocity={state['forward_velocity']:.6f} cm/s | "
                    f"pitch={state['body_pitch']:.6f} rad | "
                    f"contacts={state['ncon']} | "
                    f"warnings={state['warnings']}"
                )

        final = body.state()

        print("\nSUMMARY")
        print("-------")
        print(
            f"Height change: "
            f"{final['body_height'] - initial['body_height']:.6f} cm"
        )
        print(
            f"Pitch change: "
            f"{final['body_pitch'] - initial['body_pitch']:.6f} rad"
        )
        print("Final simulation time:", body.data.time, "seconds")
        print("Final warnings:", final["warnings"])

    finally:
        body.close()


if __name__ == "__main__":
    run_test()