import mujoco
from body.mujoco_body import MujocoBody

DT = 0.0001
DURATION = 0.1
REPORT_INTERVAL = 0.02


def main():
    body = MujocoBody(mode="force", timestep_s=DT)
    model = body.model
    data = body.data

    # Disable all actuator commands for this diagnostic.
    body.set_ctrl({name: 0.0 for name in body._act_index})

    total_steps = round(DURATION / DT)
    report_steps = round(REPORT_INTERVAL / DT)

    print("=" * 90)
    print("LEG-TO-GROUND CONTACT INSPECTION")
    print("=" * 90)

    for step in range(total_steps + 1):
        if step % report_steps == 0:
            mujoco.mj_forward(model, data)

            state = body.state()

            print(
                f"\nTime: {state['time_s']:.3f} s | "
                f"Height: {state['body_height']:.6f} cm | "
                f"Pitch: {state['body_pitch']:+.4f} rad | "
                f"Roll: {state['body_roll']:+.4f} rad"
            )

            floor_contacts = []

            for i in range(data.ncon):
                contact = data.contact[i]

                geom1 = mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    int(contact.geom1),
                )

                geom2 = mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    int(contact.geom2),
                )

                if geom1 == "floor" or geom2 == "floor":
                    foot_geom = geom2 if geom1 == "floor" else geom1

                    floor_contacts.append(
                        (foot_geom, float(contact.dist))
                    )

            if floor_contacts:
                for geom_name, distance in floor_contacts:
                    print(
                        f"  {geom_name:<42} "
                        f"distance={distance:+.7f} cm"
                    )
            else:
                print("  No floor contacts detected.")

            print("  Total floor contacts:", len(floor_contacts))

        if step < total_steps:
            body.step(DT)


if __name__ == "__main__":
    main()
