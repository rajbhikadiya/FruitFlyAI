
import mujoco

from body.native_filter_model import load_native_filter_model

model = load_native_filter_model(
    with_floor=True,
    timestep_s=0.0001,
)

data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

print("NATIVE-FILTER MODEL TEST")
print("------------------------")
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Actuators:", model.nu)
print("Activation states:", model.na)
print("Physics timestep:", model.opt.timestep)
print("Initial simulation time:", data.time)
print("Initial activation values:", data.act[:10])

print("\nSUCCESS: Model compiled and initialized.")

