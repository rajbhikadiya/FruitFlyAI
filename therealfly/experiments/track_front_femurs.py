import mujoco
from body.mujoco_body import MujocoBody

DT = 0.0001
DURATION = 0.1
REPORT_INTERVAL = 0.01


def main():
    body = MujocoBody(mode="force", timestep_s=DT)
    model = body.model
    data = body.data

    body.set_ctrl({name: 0.0 for name in body._act_index})

    joint_indices = {}

    for j in range(model.njnt):
        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            j,
        )

        if name in ("femur_T1_left", "femur_T1_right"):
            joint_indices[name] = int(model.jnt_qposadr[j])

    if len(joint_indices) != 2:
        print("Could not find both front femur joints.")
        print("Found:", list(joint_indices))
        return

    total_steps = round(DURATION / DT)
    report_steps = round(REPORT_INTERVAL / DT)

    print("=" * 85)
    print("FRONT FEMUR ANGLES DURING ZERO-CONTROL SIMULATION")
    print("=" * 85)

    print(
        f"{'TIME (s)':>10}"
        f"{'HEIGHT (cm)':>15}"
        f"{'PITCH (rad)':>15}"
        f"{'LEFT (rad)':>15}"
        f"{'RIGHT (rad)':>15}"
    )

    for step in range(total_steps + 1):
        if step % report_steps == 0:
            mujoco.mj_forward(model, data)
            state = body.state()

            left_angle = float(
                data.qpos[joint_indices["femur_T1_left"]]
            )
            right_angle = float(
                data.qpos[joint_indices["femur_T1_right"]]
            )

            print(
                f"{state['time_s']:>10.3f}"
                f"{state['body_height']:>15.6f}"
                f"{state['body_pitch']:>15.4f}"
                f"{left_angle:>15.4f}"
                f"{right_angle:>15.4f}"
            )

        if step < total_steps:
            body.step(DT)


if __name__ == "__main__":
    main()