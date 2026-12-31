import numpy as np
import mujoco

from body.mujoco_body import MujocoBody
from body.native_filter_model import load_native_filter_model


def inspect_model(label, model):
    data = mujoco.MjData(model)

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    print(f"\n=== {label} ===")
    print("Bodies:", model.nbody)
    print("Joints:", model.njnt)
    print("Actuators:", model.nu)
    print("Activation states:", model.na)
    print("Free joints:", [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
    ])

    print("\nInitial pose:")
    print("Root position:", data.qpos[:3])
    print("Root quaternion:", data.qpos[3:7])
    print("Initial contacts:", data.ncon)

    print("\nActuator groups:")
    names = [
        mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, i
        ) or ""
        for i in range(model.nu)
    ]

    for label, predicate in [
        ("Legs", lambda n: any(x in n for x in ("T1", "T2", "T3"))
         and "adhere" not in n),
        ("Wings", lambda n: "wing" in n),
        ("Antennae", lambda n: "antenna" in n),
        ("Mouth", lambda n: any(x in n for x in
                                ("rostrum", "haustellum", "labrum"))),
        ("Adhesion", lambda n: "adhere" in n),
    ]:
        matches = [n for n in names if predicate(n)]
        print(f"{label}: {len(matches)}")


def main():
    model = load_native_filter_model(
        with_floor=True,
        timestep_s=0.0001,
    )
    inspect_model("CURRENT ADAPTER MODEL", model)

    body = MujocoBody(
        mode="force",
        timestep_s=0.0001,
        with_floor=True,
    )

    try:
        print("\n=== ADAPTER RESET STATE ===")
        state = body.state()
        print("Height:", state["body_height"], "cm")
        print("Pitch:", state["body_pitch"], "rad")
        print("Roll:", state["body_roll"], "rad")
        print("Contacts:", state["ncon"])
        print("Warnings:", state["warnings"])
    finally:
        body.close()


if __name__ == "__main__":
    main()