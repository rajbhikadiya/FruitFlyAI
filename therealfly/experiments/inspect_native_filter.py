import mujoco
from body.mujoco_body import xml_path

xml_file = xml_path(with_floor=True)
spec = mujoco.MjSpec.from_file(str(xml_file))

adhesion_names = {
    "adhere_labrum_left",
    "adhere_labrum_right",
    "adhere_claw_T1_left",
    "adhere_claw_T1_right",
    "adhere_claw_T2_left",
    "adhere_claw_T2_right",
    "adhere_claw_T3_left",
    "adhere_claw_T3_right",
}

for actuator in spec.actuators:
    name = actuator.name or ""

    actuator.dyntype = mujoco.mjtDyn.mjDYN_FILTER

    if name in adhesion_names:
        actuator.dynprm[0] = 0.007
    else:
        actuator.dynprm[0] = 0.010

model = spec.compile()

print("NATIVE FILTER CONFIGURATION")
print("=" * 65)
print(f"Bodies: {model.nbody}")
print(f"Joints: {model.njnt}")
print(f"Actuators: {model.nu}")
print(f"Activation states (na): {model.na}")

print("\nACTUATOR FILTERS")
print("-" * 65)

correct = True

for i in range(model.nu):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i,
    )

    tau = float(model.actuator_dynprm[i, 0])
    expected_tau = 0.007 if name in adhesion_names else 0.010

    if abs(tau - expected_tau) > 1e-9:
        correct = False

    print(f"{name:35s} tau={tau:.4f} s")

print("\nVALIDATION")
print("-" * 65)
print(f"All 78 actuators configured correctly: {correct}")
print(f"Expected activation states: {model.nu}")
print(f"Actual activation states: {model.na}")

if model.nu != 78 or model.na != 78 or not correct:
    raise RuntimeError("Filter validation failed.")

print("\nSUCCESS: Native filter configuration is valid.")