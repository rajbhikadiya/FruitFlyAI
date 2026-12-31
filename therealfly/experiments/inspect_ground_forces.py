import mujoco
import numpy as np
from body.mujoco_body import MujocoBody


def main():
    body = MujocoBody(mode="force", timestep_s=0.0001)

    model = body.model
    data = body.data

    mujoco.mj_forward(model, data)

    print("=" * 85)
    print("INITIAL CONTACT FORCE INSPECTION")
    print("=" * 85)
    print("Contact count:", data.ncon)

    total_normal_force = 0.0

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

        force = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(model, data, i, force)

        normal_force = float(force[0])

        print(f"\nContact {i}: {geom1} <-> {geom2}")
        print(f"  Distance: {contact.dist:+.8f} cm")
        print(f"  Normal force: {normal_force:.8f}")

        if geom1 == "floor" or geom2 == "floor":
            total_normal_force += normal_force

    print("\n" + "=" * 85)
    print(
        "Sum of reported floor-contact normal forces:",
        f"{total_normal_force:.8f}",
    )
    print("=" * 85)


if __name__ == "__main__":
    main()