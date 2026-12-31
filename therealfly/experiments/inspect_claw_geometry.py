
import mujoco
import numpy as np
from body.model import load, standing_pose

model = load(with_floor=True)
data = standing_pose(model)

mujoco.mj_forward(model, data)

thorax_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "thorax",
)

if thorax_id < 0:
    print("Could not find a body named 'thorax'.")
    print("Available body names:")
    for i in range(model.nbody):
        print(mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, i
        ))
    raise SystemExit

thorax_position = data.xpos[thorax_id].copy()

print("Thorax position (cm):", thorax_position)
print("\n=== CLAW GEOMETRY ===")
print("Claw positions are relative to the thorax.")
print("x = forward/backward, y = side-to-side, z = vertical")
print()

for geom_id in range(model.ngeom):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        geom_id,
    )

    if name and name.startswith("tarsal_claw_"):
        position = data.geom_xpos[geom_id].copy()
        relative = position - thorax_position

        print(
            f"{name:38s} "
            f"x={relative[0]:+.5f} "
            f"y={relative[1]:+.5f} "
            f"z={relative[2]:+.5f} cm"
        )

print("\n=== INITIAL FLOOR CONTACTS ===")

for contact in data.contact[:data.ncon]:
    name1 = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)
    )
    name2 = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)
    )

    if "floor" in (name1, name2):
        print(
            f"{name1} <-> {name2} "
            f"distance={contact.dist:+.6f} cm"
        )
