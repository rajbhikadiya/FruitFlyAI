from body.mujoco_body import MujocoBody

body = MujocoBody(
    mode="force",
    timestep_s=0.0001,
)

try:
    model = body.model
    data = body.data

    print("=" * 70)
    print("INITIAL JOINT POSITION MAPPING")
    print("=" * 70)

    print("\nNonzero initial joint coordinates:")
    found = False

    for joint_id in range(model.njnt):
        name = model.joint(joint_id).name
        joint_type = int(model.jnt_type[joint_id])
        qpos_start = int(model.jnt_qposadr[joint_id])

        # Free joints have seven position coordinates.
        # Ball joints have four; hinge and slide joints have one.
        if joint_type == 0:
            width = 7
        elif joint_type == 1:
            width = 4
        else:
            width = 1

        values = data.qpos[qpos_start:qpos_start + width]

        if any(abs(float(value)) > 1e-8 for value in values):
            found = True
            print(
                f"Joint: {name}"
                f" | Type: {joint_type}"
                f" | qpos index: {qpos_start}"
                f" | Initial values: {values}"
            )

    if not found:
        print("No nonzero joint coordinates found.")

    print("\nINITIAL BODY ROOT POSITION")
    print("Root position:", data.qpos[:3])
    print("Root quaternion:", data.qpos[3:7])

    print("\nINITIAL CONTACT DETAILS")
    print("Number of contacts:", data.ncon)

    for i in range(data.ncon):
        contact = data.contact[i]

        geom1 = model.geom(contact.geom1).name
        geom2 = model.geom(contact.geom2).name

        print(
            f"Contact {i + 1}: "
            f"{geom1} <-> {geom2}"
            f" | position={contact.pos}"
            f" | distance={contact.dist:.6f}"
        )

finally:
    body.close()