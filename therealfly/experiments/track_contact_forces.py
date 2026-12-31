import mujoco
import numpy as np
from body.mujoco_body import MujocoBody

DT = 0.0001
DURATION = 0.1
REPORT_INTERVAL = 0.02


def main():
    body = MujocoBody(mode="force", timestep_s=DT)
    model = body.model
    data = body.data

    body.set_ctrl({name: 0.0 for name in body._act_index})

    total_steps = round(DURATION / DT)
    report_steps = round(REPORT_INTERVAL / DT)

    print("=" * 90)
    print("CONTACT-FORCE EVOLUTION")
    print("=" * 90)

    for step in range(total_steps + 1):
        if step % report_steps == 0:
            mujoco.mj_forward(model, data)

            labrum_force = 0.0
            floor_force = 0.0
            labrum_contacts = 0
            floor_contacts = 0

            for i in range(data.ncon):
                contact = data.contact[i]

                geom1 = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)
                )
                geom2 = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)
                )

                force = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(model, data, i, force)

                if geom1 and geom2 and "labrum" in geom1 and "labrum" in geom2:
                    labrum_force += force[0]
                    labrum_contacts += 1

                if geom1 == "floor" or geom2 == "floor":
                    floor_force += force[0]
                    floor_contacts += 1

            state = body.state()

            print(
                f"t={state['time_s']:.3f}s | "
                f"height={state['body_height']:.6f}cm | "
                f"pitch={state['body_pitch']:+.4f}rad | "
                f"roll={state['body_roll']:+.4f}rad | "
                f"labrum_contacts={labrum_contacts} | "
                f"labrum_force={labrum_force:.4f} | "
                f"floor_contacts={floor_contacts} | "
                f"floor_force={floor_force:.4f}"
            )

        if step < total_steps:
            body.step(DT)


if __name__ == "__main__":
    main()