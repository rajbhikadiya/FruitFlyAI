import sys
import inspect

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim

from body.coupling import (
    MotorMap,
    Coupling,
    joints_from_actuators_json,
)

from body.mujoco_body import MujocoBody


print("=== 1. MOTOR MAPPING IMPLEMENTATION ===")
print(inspect.getsource(MotorMap))

print("\n=== 2. COUPLING IMPLEMENTATION ===")
print(inspect.getsource(Coupling))

print("\n=== 3. ACTUATOR-TO-JOINT MAPPING ===")

body = MujocoBody(mode="force", timestep_s=0.0001)

joints = joints_from_actuators_json()

print("Number of MuJoCo actuators:", len(body._act_index))
print("Number of joint records:", len(joints))

print("\nActuator names:")
for name in body._act_index:
    print(" ", name)

print("\n=== 4. MOTOR-RELATED NEURON TYPE INDICES ===")

brain = flysim.FlyBrain()

keywords = (
    "MN",
    "motor",
    "flexor",
    "extensor",
    "reductor",
    "abductor",
    "adductor",
    "trochanter",
    "tibia",
    "femur",
    "tarsus",
)

for i, name in enumerate(brain.type_names):
    if any(k.lower() in str(name).lower() for k in keywords):
        print(f"{i:5d}: {name}")