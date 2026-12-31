from body.mujoco_body import MujocoBody

body = MujocoBody(
    mode="force",
    timestep_s=0.0001,
)

try:
    print("=" * 60)
    print("MUJOCO MODEL DIAGNOSTICS")
    print("=" * 60)

    print("\nMODEL")
    print("Number of bodies:", body.model.nbody)
    print("Number of joints:", body.model.njnt)
    print("Number of actuators:", body.model.nu)
    print("Number of geoms:", body.model.ngeom)
    print("Physics timestep:", body.model.opt.timestep)
    print("Gravity:", body.model.opt.gravity)

    print("\nINITIAL STATE")
    state = body.state()

    for key in (
        "body_height",
        "body_pitch",
        "body_roll",
        "forward_velocity",
        "xy_position",
        "ncon",
        "warnings",
    ):
        print(f"{key}: {state.get(key)}")

    print("\nINITIAL JOINT POSITIONS")
    print("Number of joint positions:", len(body.data.qpos))
    print("First 30 qpos values:")
    print(body.data.qpos[:30])

    print("\nINITIAL JOINT VELOCITIES")
    print("Number of joint velocities:", len(body.data.qvel))
    print("First 30 qvel values:")
    print(body.data.qvel[:30])

    print("\nFLOOR / GROUND GEOMETRY")
    for i in range(body.model.ngeom):
        name = body.model.geom(i).name
        geom_type = body.model.geom(i).type
        position = body.data.geom_xpos[i].copy()

        if name and (
            "floor" in name.lower()
            or "ground" in name.lower()
        ):
            print(
                "Name:", name,
                "| Type:", geom_type,
                "| Position:", position,
            )

    print("\nACTUATOR CONTROL RANGES")
    print("First 10 actuator names and ranges:")

    for name, index in list(body._act_index.items())[:10]:
        print(
            name,
            "| ctrl range:",
            body.model.actuator_ctrlrange[index],
        )

finally:
    body.close()