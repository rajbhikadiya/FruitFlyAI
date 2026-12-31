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

    # Disable all actuator commands.
    body.set_ctrl({name: 0.0 for name in body._act_index})

    total_steps = round(DURATION / DT)
    report_steps = round(REPORT_INTERVAL / DT)

    print("=" * 90)
    print("INDIVIDUAL LEG SUPPORT FORCES")
    print("=" * 90)

    for step in range(total_steps + 1):
        if step % report_steps == 0:
            mujoco.mj_forward(model, data)

            state = body.state()
            forces = {}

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

                if geom1 == "floor":
                    foot = geom2
                elif geom2 == "floor":
                    foot = geom1
                else:
                    continue

                if not foot or not foot.startswith("tarsal_claw_"):
                    continue

                wrench = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(model, data, i, wrench)

                forces[foot] = (
                    float(wrench[0]),
                    float(contact.dist),
                )

            print(
                f"\nTime={state['time_s']:.3f}s | "
                f"height={state['body_height']:.6f}cm | "
                f"pitch={state['body_pitch']:+.4f}rad"
            )

            for leg in [
                "T1_left",
                "T1_right",
                "T2_left",
                "T2_right",
                "T3_left",
                "T3_right",
            ]:
                name = f"tarsal_claw_{leg}_collision"

                if name in forces:
                    force, distance = forces[name]
                    print(
                        f"  {leg:<8} "
                        f"normal_force={force:10.5f} | "
                        f"distance={distance:+.7f}cm"
                    )
                else:
                    print(f"  {leg:<8} no reported floor contact")

            print("  Reported claw contacts:", len(forces))

        if step < total_steps:
            body.step(DT)


if __name__ == "__main__":
    main()