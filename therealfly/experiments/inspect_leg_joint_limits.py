import mujoco
from body.mujoco_body import MujocoBody


def main():
    body = MujocoBody(mode="force", timestep_s=0.0001)

    model = body.model
    data = body.data

    print("=" * 100)
    print("LEG JOINT ANGLES, SPRING REFERENCES, AND JOINT LIMITS")
    print("=" * 100)

    print(
        f"{'JOINT':<28}"
        f"{'INITIAL':>12}"
        f"{'SPRING REF':>14}"
        f"{'LIMITED':>10}"
        f"{'LOWER':>14}"
        f"{'UPPER':>14}"
    )

    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            j,
        )

        if not name or not any(
            part in name
            for part in ("coxa", "femur", "tibia", "tarsus")
        ):
            continue

        qpos_index = model.jnt_qposadr[j]

        initial_angle = float(data.qpos[qpos_index])
        spring_angle = float(model.qpos_spring[qpos_index])
        limited = bool(model.jnt_limited[j])

        if limited:
            lower = float(model.jnt_range[j, 0])
            upper = float(model.jnt_range[j, 1])
        else:
            lower = float("nan")
            upper = float("nan")

        print(
            f"{name:<28}"
            f"{initial_angle:>12.4f}"
            f"{spring_angle:>14.4f}"
            f"{str(limited):>10}"
            f"{lower:>14.4f}"
            f"{upper:>14.4f}"
        )

    print("\nUnits: hinge angles and limits are in radians.")


if __name__ == "__main__":
    main()