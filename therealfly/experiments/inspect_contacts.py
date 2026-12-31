import mujoco
from body.mujoco_body import MujocoBody


TARGETS = [
    "tibia_T2_left",
    "tibia_T2_right",
    "coxa_T3_left",
    "coxa_T3_right",
    "tibia_T1_left",
    "tibia_T1_right",
    "tarsus_T3_left",
    "tarsus_T3_right",
]


def main():

    body = MujocoBody(
        mode="force",
        timestep_s=0.0001,
    )

    try:
        model = body.model
        data = body.data

        print("=== INITIAL MODEL CONTACTS ===")
        print("Number of contacts:", data.ncon)

        for i in range(data.ncon):
            contact = data.contact[i]

            geom1 = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                contact.geom1,
            )

            geom2 = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                contact.geom2,
            )

            print(f"Contact {i}: {geom1} <-> {geom2}")
            print("  Distance:", float(contact.dist))

        print("\n=== TARGET JOINT LIMITS ===")

        for name in TARGETS:

            for j in range(model.njnt):

                joint_name = mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    j,
                )

                if joint_name != name:
                    continue

                print(f"\n{name}")
                print("  Limited:", bool(model.jnt_limited[j]))
                print("  Range:", model.jnt_range[j].tolist())
                print(
                    "  Spring reference:",
                    float(model.qpos_spring[model.jnt_qposadr[j]]),
                )

        print("\n=== CONTACTS AFTER 0.005 SECONDS ===")

        body.reset()
        mujoco.mj_forward(model, data)

        for _ in range(50):
            mujoco.mj_step(model, data)

        print("Number of contacts:", data.ncon)

        for i in range(data.ncon):
            contact = data.contact[i]

            geom1 = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                contact.geom1,
            )

            geom2 = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                contact.geom2,
            )

            print(f"Contact {i}: {geom1} <-> {geom2}")
            print("  Distance:", float(contact.dist))

    finally:
        body.close()


if __name__ == "__main__":
    main()