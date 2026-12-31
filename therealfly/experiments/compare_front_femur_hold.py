import mujoco
from body.mujoco_body import MujocoBody

DT = 0.0001
DURATION = 0.1
REPORT_INTERVAL = 0.02

# Diagnostic gains, in the model's force and angle units.
KP = 0.05
KD = 0.002


def run_trial(hold_front_femurs):
    body = MujocoBody(mode="force", timestep_s=DT)
    model = body.model
    data = body.data

    body.set_ctrl({name: 0.0 for name in body._act_index})

    target_names = ("femur_T1_left", "femur_T1_right")
    joint_ids = {}

    for j in range(model.njnt):
        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            j,
        )

        if name in target_names:
            joint_ids[name] = j

    actuator_ids = {}

    for actuator_id in range(model.nu):
        actuator_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_id,
        )

        if actuator_name in target_names:
            actuator_ids[actuator_name] = actuator_id

    if len(joint_ids) != 2 or len(actuator_ids) != 2:
        raise RuntimeError(
            f"Could not find both target joints and actuators. "
            f"Joints={list(joint_ids)}, actuators={list(actuator_ids)}"
        )

    total_steps = round(DURATION / DT)
    report_steps = round(REPORT_INTERVAL / DT)
    records = []

    for step in range(total_steps + 1):
        if step % report_steps == 0:
            mujoco.mj_forward(model, data)
            state = body.state()

            record = {
                "time": state["time_s"],
                "height": state["body_height"],
                "pitch": state["body_pitch"],
                "roll": state["body_roll"],
                "left": float(
                    data.qpos[model.jnt_qposadr[joint_ids["femur_T1_left"]]]
                ),
                "right": float(
                    data.qpos[model.jnt_qposadr[joint_ids["femur_T1_right"]]]
                ),
            }
            records.append(record)

        if step == total_steps:
            break

        if hold_front_femurs:
            # Recompute velocities and other derived state before calculating PD.
            mujoco.mj_forward(model, data)

            for name in target_names:
                j = joint_ids[name]
                actuator_id = actuator_ids[name]

                qpos_index = int(model.jnt_qposadr[j])
                dof_index = int(model.jnt_dofadr[j])

                angle = float(data.qpos[qpos_index])
                angular_velocity = float(data.qvel[dof_index])

                control = -KP * angle - KD * angular_velocity
                data.ctrl[actuator_id] = max(-1.0, min(1.0, control))

        body.step(DT)

    return records


def print_records(title, records):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)
    print(
        f"{'TIME':>8}{'HEIGHT':>14}{'PITCH':>12}"
        f"{'ROLL':>12}{'LEFT FEMUR':>14}{'RIGHT FEMUR':>15}"
    )

    for r in records:
        print(
            f"{r['time']:>8.3f}"
            f"{r['height']:>14.6f}"
            f"{r['pitch']:>12.4f}"
            f"{r['roll']:>12.4f}"
            f"{r['left']:>14.4f}"
            f"{r['right']:>15.4f}"
        )


def main():
    baseline = run_trial(hold_front_femurs=False)
    held = run_trial(hold_front_femurs=True)

    print_records("TRIAL A: ZERO CONTROLS", baseline)
    print_records("TRIAL B: FRONT FEMURS HELD NEAR ZERO", held)

    print("\nFINAL COMPARISON")
    print(
        f"Baseline height: {baseline[-1]['height']:.6f} cm | "
        f"pitch: {baseline[-1]['pitch']:+.4f} rad"
    )
    print(
        f"Front-femur hold height: {held[-1]['height']:.6f} cm | "
        f"pitch: {held[-1]['pitch']:+.4f} rad"
    )


if __name__ == "__main__":
    main()