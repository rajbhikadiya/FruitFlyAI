
import mujoco
from body.mujoco_body import MujocoBody

body = MujocoBody(mode="force", timestep_s=0.0001)
model = body.model
data = body.data

print("\n=== MODEL INFORMATION ===")
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Actuators:", model.nu)
print("Keyframes:", model.nkey)

print("\n=== KEYFRAME NAMES ===")
for i in range(model.nkey):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_KEY,
        i,
    )
    print(f"Keyframe {i}: {name}")

print("\n=== INITIAL BODY STATE ===")
state = body.state()

for key in (
    "body_height",
    "body_pitch",
    "body_roll",
    "xy_position",
    "forward_velocity",
    "ncon",
    "warnings",
):
    print(f"{key}: {state.get(key)}")

print("\n=== INITIAL LEG JOINT ANGLES ===")
for j in range(model.njnt):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        j,
    )

    if name and any(
        name.startswith(prefix)
        for prefix in ("coxa_", "femur_", "tibia_", "tarsus_")
    ):
        qpos_index = int(model.jnt_qposadr[j])
        angle = float(data.qpos[qpos_index])
        spring = float(model.qpos_spring[qpos_index])

        print(
            f"{name:25s} "
            f"angle={angle:+.4f} "
            f"spring_reference={spring:+.4f}"
        )

