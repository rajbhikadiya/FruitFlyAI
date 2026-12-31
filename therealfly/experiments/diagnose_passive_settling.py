import time
from body.mujoco_body import MujocoBody

body = MujocoBody(mode="force", strict=False)

try:
    # Explicitly set every actuator control to zero.
    body.set_ctrl({
        name: 0.0
        for name in body._act_index
    })

    checkpoints = [
        0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00
    ]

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

    print("Zero-control passive stability test")
    print(f"Timestep: {body.timestep_s} s")
    report("t=0.00s")

    start = time.perf_counter()
    next_checkpoint = 0

    total_steps = round(1.0 / body.timestep_s)

    for step in range(1, total_steps + 1):
        body.step(body.timestep_s)

        t = body.state()["time_s"]

        if (
            next_checkpoint < len(checkpoints)
            and t >= checkpoints[next_checkpoint]
        ):
            report(f"t={t:.2f}s")
            next_checkpoint += 1

    print(
        f"\nWall time: "
        f"{time.perf_counter() - start:.2f} seconds"
    )

finally:
    body.close()