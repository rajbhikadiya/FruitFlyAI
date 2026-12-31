import time
from body.mujoco_body import MujocoBody


def run_test(mode, duration_s=0.5):
    body = MujocoBody(mode=mode, strict=False)

    try:
        # In force mode, explicitly command zero to every actuator.
        # In position mode, preserve the resting controls established by reset().
        if mode == "force":
            body.set_ctrl({
                name: 0.0
                for name in body._act_index
            })

        print(f"\n=== {mode.upper()} MODE ===")

        def report(label):
            s = body.state()
            print(
                f"{label:>8} | "
                f"height={s['body_height']:.6f} cm | "
                f"velocity={s['forward_velocity']:.6f} cm/s | "
                f"pitch={s['body_pitch']:.6f} rad | "
                f"roll={s['body_roll']:.6f} rad | "
                f"contacts={s['ncon']} | "
                f"warnings={s['warnings']}"
            )

        report("t=0.00s")

        dt = body.timestep_s
        total_steps = round(duration_s / dt)
        checkpoints = {200, 500, 1000, 2000, 3000, 5000}

        start = time.perf_counter()

        for step in range(1, total_steps + 1):
            body.step(dt)

            if step in checkpoints and step <= total_steps:
                report(f"t={body.state()['time_s']:.2f}s")

        print(f"Wall time: {time.perf_counter() - start:.2f} seconds")

    finally:
        body.close()


run_test("force")
run_test("position")