import mujoco
from body.model import load

model = load(with_floor=True)

print("=== ORIGINAL BODY MODEL ===")
print("Timestep:", model.opt.timestep)
print("Number of actuators:", model.nu)
print("Number of activation states:", model.na)

targets = [
    "coxa_abduct_T1_left",
    "femur_T1_left",
    "tibia_T1_left",
    "tarsus2_T1_left",
    "adhere_claw_T1_left",
]

print("\n=== SELECTED ACTUATOR DYNAMICS ===")

for target in targets:
    found = False

    for i in range(model.nu):
        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            i
        )

        if name == target:
            found = True

            print(f"\n{name}")
            print("  actuator id:", i)
            print("  dynamics type:", int(model.actuator_dyntype[i]))
            print("  dynamics parameters:", model.actuator_dynprm[i].tolist())
            print("  gain type:", int(model.actuator_gaintype[i]))
            print("  gain parameters:", model.actuator_gainprm[i].tolist())
            print("  bias type:", int(model.actuator_biastype[i]))
            print("  bias parameters:", model.actuator_biasprm[i].tolist())
            print("  control range:", model.actuator_ctrlrange[i].tolist())
            print("  control limited:", bool(model.actuator_ctrllimited[i]))
            print("  force limited:", bool(model.actuator_forcelimited[i]))
            break

    if not found:
        print(f"\nActuator not found: {target}")