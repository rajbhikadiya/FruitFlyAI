import mujoco
from body.mujoco_body import MujocoBody

DT = 0.0001
DURATION = 0.1
REPORT_INTERVAL = 0.02
TOP_N = 10


def main():
    body = MujocoBody(mode="force", timestep_s=DT)
    model = body.model
    data = body.data

    # Zero all actuator commands.
    body.set_ctrl({name: 0.0 for name in body._act_index})

    joints = []

    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            j,
        )

        if not name or not any(
            part in name
            for part in ("coxa", "femur", "tibia", "tarsus")
        ):
            continue

        if not model.jnt_limited[j]:
            continue

        joints.append(
            (
                name,
                int(model.jnt_qposadr[j]),
                float(model.jnt_range[j, 0]),
                float(model.jnt_range[j, 1]),
            )
        )

    total_steps = round(DURATION / DT)
    report_steps = round(REPORT_INTERVAL / DT)

    print("=" * 100)
    print("JOINT LIMIT MONITOR DURING ZERO-CONTROL FALL")
    print("=" * 100)

    for step in range(total_steps + 1):
        if step % report_steps == 0:
            mujoco.mj_forward(model, data)

            state = body.state()
            margins = []

            for name, qpos_index, lower, upper in joints:
                angle = float(data.qpos[qpos_index])

                lower_margin = angle - lower
                upper_margin = upper - angle
                nearest_margin = min(lower_margin, upper_margin)

                if lower_margin <= upper_margin:
                    nearest_side = "LOWER"
                else:
                    nearest_side = "UPPER"

                margins.append(
                    (
                        nearest_margin,
                        name,
                        angle,
                        lower,
                        upper,
                        nearest_side,
                    )
                )

            margins.sort(key=lambda item: item[0])

            print(
                f"\nTime={state['time_s']:.3f}s | "
                f"height={state['body_height']:.6f}cm | "
                f"pitch={state['body_pitch']:+.4f}rad"
            )

            print(
                f"{'JOINT':<27}"
                f"{'ANGLE':>10}"
                f"{'LOWER':>10}"
                f"{'UPPER':>10}"
                f"{'MARGIN':>10}"
                f"{'NEAREST':>10}"
            )

            for (
                margin,
                name,
                angle,
                lower,
                upper,
                side,
            ) in margins[:TOP_N]:
                print(
                    f"{name:<27}"
                    f"{angle:>10.4f}"
                    f"{lower:>10.4f}"
                    f"{upper:>10.4f}"
                    f"{margin:>10.4f}"
                    f"{side:>10}"
                )

        if step < total_steps:
            body.step(DT)


if __name__ == "__main__":
    main()
