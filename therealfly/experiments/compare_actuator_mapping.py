import json
from collections import Counter

from body.mujoco_body import MujocoBody

body = MujocoBody(mode="force", timestep_s=0.0001)

try:
    model = body.model

    print("=== YOUR MUJOCO MODEL ===")
    print("Total actuators:", model.nu)
    print("Total joints:", model.njnt)
    print("Total DOFs:", model.nv)
    print("Physics timestep:", model.opt.timestep)

    print("\n=== ACTUATOR NAME INVENTORY ===")

    actuator_names = list(body._act_index.keys())

    for i, name in enumerate(actuator_names):
        aid = body._act_index[name]

        print(
            f"{i:02d} | "
            f"id={aid:02d} | "
            f"name={name}"
        )

    print("\n=== ACTUATOR TRANSMISSION AND DYNAMICS ===")

    transmission_counts = Counter()
    activation_counts = Counter()

    for name, aid in body._act_index.items():
        transmission_type = int(model.actuator_trntype[aid])
        dynamics_type = int(model.actuator_dyntype[aid])

        transmission_counts[transmission_type] += 1
        activation_counts[dynamics_type] += 1

        gain = float(model.actuator_gainprm[aid, 0])
        bias = model.actuator_biasprm[aid, :3].tolist()
        ctrl_range = model.actuator_ctrlrange[aid].tolist()

        print(
            f"{name:35s} "
            f"transmission={transmission_type} "
            f"dynamics={dynamics_type} "
            f"gain={gain:.4f} "
            f"bias={bias} "
            f"ctrlrange={ctrl_range}"
        )

    print("\n=== SUMMARY ===")
    print("Transmission type counts:", dict(transmission_counts))
    print("Activation dynamics counts:", dict(activation_counts))

    print("\n=== JOINT DEFINITIONS ===")

    joints = list(body.joints())
    print("Joint definitions:", len(joints))

    for joint in joints:
        print(
            f"{joint['name']:30s} "
            f"actuator={joint['actuator']} "
            f"leg={joint['leg']} "
            f"side={joint['side']} "
            f"type={joint['joint_type']} "
            f"rest={joint['rest']}"
        )

finally:
    del body