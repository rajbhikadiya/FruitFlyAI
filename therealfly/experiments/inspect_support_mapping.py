from body.mujoco_body import MujocoBody

body = MujocoBody(mode="force", strict=False)

try:
    joints = list(body.joints())
    angles = body.state()["joint_angles"]
    velocities = body.state()["joint_velocities"]

    print("=== LEG JOINT / ACTUATOR MAPPING ===")

    count = 0

    for joint in joints:
        if not joint.get("leg"):
            continue

        name = joint["name"]
        actuator = joint.get("actuator")

        print(f"\nJoint:       {name}")
        print(f"Actuator:    {actuator}")
        print(f"Rest angle:  {joint.get('rest')}")
        print(f"Range:       {joint.get('range')}")
        print(f"Control mode:{joint.get('mode')}")
        print(f"Initial q:   {angles.get(name)}")
        print(f"Initial qvel:{velocities.get(name)}")

        if actuator in body._act_index:
            print(
                f"Actuator ID: {body._act_index[actuator]}"
            )
        else:
            print("Actuator ID: not found in _act_index")

        count += 1

        if count >= 12:
            break

    print("\n=== BODY INITIAL STATE ===")
    print(body.state())

finally:
    body.close()