import mujoco
import numpy as np
from body.model import load, standing_pose

model = load(with_floor=True)
data = standing_pose(model)

dt = 0.0001
duration = 0.1
sample_every = 200

floor_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "floor"
)

if floor_id < 0:
    print("Could not find floor geom.")
    raise SystemExit

print("=== PASSIVE STANDING SUPPORT ===")
print("No actuator controls are applied.")
print("Time | Height | Pitch | Roll | Floor normal force by claw")

for step in range(int(duration / dt) + 1):
    if step % sample_every == 0:
        mujoco.mj_forward(model, data)

        forces = {}
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]

            if floor_id not in (contact.geom1, contact.geom2):
                continue

            other_geom = (
                contact.geom2
                if contact.geom1 == floor_id
                else contact.geom1
            )

            geom_name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                int(other_geom)
            )

            wrench = np.zeros(6)
            mujoco.mj_contactForce(
                model, data, contact_id, wrench
            )

            # Contact-frame normal force magnitude.
            forces[geom_name] = max(0.0, float(wrench[0]))

        thorax_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            "thorax"
        )

        height = data.xpos[thorax_id][2]
        pitch = data.xquat[thorax_id].copy()

        quat = pitch
        w, x, y, z = quat

        pitch_rad = np.arctan2(
            2 * (w * y - z * x),
            1 - 2 * (x * x + y * y)
        )
        roll_rad = np.arcsin(
            np.clip(2 * (w * x + y * z), -1.0, 1.0)
        )

        print(
            f"{step * dt:5.3f} | "
            f"{height:+.5f} | "
            f"{pitch_rad:+.4f} | "
            f"{roll_rad:+.4f} | "
            f"{forces}"
        )

    if step < int(duration / dt):
        mujoco.mj_step(model, data)