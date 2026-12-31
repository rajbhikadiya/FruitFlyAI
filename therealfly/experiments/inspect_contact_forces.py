import mujoco
import numpy as np

from body.mujoco_body import MujocoBody


TARGETS = (
    "tarsal_claw",
    "coxa_T3",
    "femur_T3",
    "wing_",
    "labrum",
)

body = MujocoBody(mode="force", timestep_s=0.0001)

try:
    model = body.model
    data = body.data

    def get_geom_name(geom_id):
        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom_id,
        )
        return name or f"geom_{geom_id}"

    def print_contacts(label):
        print(f"\n=== {label} ===")
        print("Simulation time:", data.time)
        print("Number of contacts:", data.ncon)

        for i in range(data.ncon):
            contact = data.contact[i]

            geom1 = get_geom_name(contact.geom1)
            geom2 = get_geom_name(contact.geom2)

            pair = f"{geom1} <-> {geom2}"

            if not any(target in pair for target in TARGETS):
                continue

            force = np.zeros(6, dtype=np.float64)

            mujoco.mj_contactForce(
                model,
                data,
                i,
                force,
            )

            print(f"\nContact {i}: {pair}")
            print("  Distance:", contact.dist)
            print("  Normal force:", force[0])
            print("  Tangential force 1:", force[1])
            print("  Tangential force 2:", force[2])

    # Inspect the initial state.
    body.reset()
    mujoco.mj_forward(model, data)
    print_contacts("INITIAL CONTACT FORCES")

    # Inspect after 5 milliseconds.
    for _ in range(50):
        mujoco.mj_step(model, data)

    print_contacts("CONTACT FORCES AFTER 0.005 SECONDS")

    # Inspect after 70 milliseconds.
    for _ in range(650):
        mujoco.mj_step(model, data)

    print_contacts("CONTACT FORCES AFTER 0.070 SECONDS")

finally:
    body.close()