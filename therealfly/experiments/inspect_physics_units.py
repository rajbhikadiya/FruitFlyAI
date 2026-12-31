from body.mujoco_body import MujocoBody
import mujoco

body = MujocoBody(mode="force", timestep_s=0.0001)

try:
    model = body.model
    data = body.data

    print("=" * 70)
    print("PHYSICS AND UNIT DIAGNOSTIC")
    print("=" * 70)

    print("\n1. MUJOCO VERSION")
    print(mujoco.__version__)

    print("\n2. GRAVITY AND TIMESTEP")
    print("Gravity:", model.opt.gravity)
    print("Timestep:", model.opt.timestep)
    print("Integrator:", model.opt.integrator)

    print("\n3. MODEL DIMENSIONS")
    print("Bodies:", model.nbody)
    print("Joints:", model.njnt)
    print("Actuators:", model.nu)
    print("Geometries:", model.ngeom)

    print("\n4. INITIAL BODY STATE")
    print("Body height:", body.state()["body_height"])
    print("Body position:", data.qpos[:3])
    print("Root quaternion:", data.qpos[3:7])
    print("Floor position:")

    floor_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
    )

    if floor_id >= 0:
        print(model.geom_pos[floor_id])
        print("Floor size:", model.geom_size[floor_id])
    else:
        print("Floor geometry not found by the name 'floor'.")

    print("\n5. LEG ACTUATOR FORCE LIMITS")
    print(
        "Name".ljust(28),
        "Force limited".ljust(15),
        "Force range"
    )

    for name, actuator_id in body._act_index.items():
        if any(part in name.lower() for part in (
            "coxa", "femur", "tibia", "tarsus"
        )):
            limited = bool(model.actuator_forcelimited[actuator_id])
            force_range = model.actuator_forcerange[actuator_id]

            print(
                name.ljust(28),
                str(limited).ljust(15),
                force_range
            )

    print("\n6. ACTUATOR GAIN AND BIAS TYPES")
    for name in (
        "coxa_T1_left",
        "tibia_T1_left",
        "tarsus2_T1_left",
    ):
        actuator_id = body._act_index.get(name)

        if actuator_id is None:
            print(name, "- not found")
            continue

        print(
            name,
            "| gain type:",
            int(model.actuator_gaintype[actuator_id]),
            "| bias type:",
            int(model.actuator_biastype[actuator_id]),
            "| gain:",
            model.actuator_gainprm[actuator_id][:3],
            "| bias:",
            model.actuator_biasprm[actuator_id][:3],
        )

    print("\n7. JOINT ACTUATOR TRANSMISSION")
    for name in (
        "coxa_T1_left",
        "tibia_T1_left",
        "tarsus2_T1_left",
    ):
        actuator_id = body._act_index.get(name)

        if actuator_id is not None:
            print(
                name,
                "| transmission:",
                int(model.actuator_trntype[actuator_id]),
                "| target:",
                model.actuator_trnid[actuator_id],
            )

    print("\n8. INITIAL CONTACTS")
    print("Contact count:", data.ncon)
    print("Initial warnings:", body.state()["warnings"])

finally:
    body.close()