
import mujoco
from body.mujoco_body import MujocoBody


DT = 0.0001
DURATION = 0.1
SAMPLE_EVERY = 200


def get_geom_name(model, geom_id):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        int(geom_id),
    )
    return name or ""


def count_claw_contacts(model, data):
    claws = set()

    for contact in data.contact[:data.ncon]:
        name1 = get_geom_name(model, contact.geom1)
        name2 = get_geom_name(model, contact.geom2)

        if name1 == "floor" and name2.startswith("tarsal_claw_"):
            claws.add(name2)
        elif name2 == "floor" and name1.startswith("tarsal_claw_"):
            claws.add(name1)

    return len(claws)


def run_trial(hold_front_femurs):
    body = MujocoBody(mode="force", timestep_s=DT)

    try:
        model = body.model
        data = body.data

        mujoco.mj_forward(model, data)

        initial_height = body.state()["body_height"]

        femur_ids = {}
        for side in ("left", "right"):
            name = f"femur_T1_{side}"
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            if joint_id >= 0:
                femur_ids[name] = int(model.jnt_qposadr[joint_id])

        print(
            "\n=== TEST:",
            "front femur hold" if hold_front_femurs else "zero controls",
            "===",
        )
        print(
            "time_s | height_cm | pitch_rad | roll_rad | "
            "claw_contacts | front_femurs_rad"
        )

        total_steps = round(DURATION / DT)

        for step in range(total_steps + 1):
            if step % SAMPLE_EVERY == 0:
                state = body.state()
                femurs = ", ".join(
                    f"{name}={data.qpos[q]:+.4f}"
                    for name, q in femur_ids.items()
                )

                print(
                    f"{state['time_s']:.3f} | "
                    f"{state['body_height']:.6f} | "
                    f"{state['body_pitch']:+.4f} | "
                    f"{state['body_roll']:+.4f} | "
                    f"{count_claw_contacts(model, data)} | "
                    f"{femurs}"
                )

            if step == total_steps:
                break

            controls = {}

            if hold_front_femurs:
                for name, q in femur_ids.items():
                    angle = float(data.qpos[q])
                    velocity = float(data.qvel[model.jnt_dofadr[
                        mujoco.mj_name2id(
                            model,
                            mujoco.mjtObj.mjOBJ_JOINT,
                            name,
                        )
                    ]])

                    # Gentle diagnostic PD hold around the initial angle.
                    controls[name] = -0.05 * angle - 0.002 * velocity

            body.set_ctrl(controls)
            body.step(DT)

        final = body.state()

        print("Initial height:", initial_height)
        print("Final height:", final["body_height"])
        print("Height change:", final["body_height"] - initial_height)
        print("Final pitch:", final["body_pitch"])
        print("Final roll:", final["body_roll"])
        print("Warnings:", final["warnings"])

    finally:
        body.close()


if __name__ == "__main__":
    run_trial(False)
    run_trial(True)
