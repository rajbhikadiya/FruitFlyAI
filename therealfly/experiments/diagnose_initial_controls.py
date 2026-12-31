import sys
import numpy as np
sys.path.insert(0, r"C:\\FruitFlyAI\\flybrain")
import flysim_fast as flysim
import mujoco
from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling, joints_from_actuators_json
from body.signs import load_signs

body = MujocoBody(mode="force", timestep_s=0.0001)
try:
    joints = joints_from_actuators_json()
    coupling = Coupling(MotorMap.load(), joints, signs=load_signs())
    proprioception = Proprioception(load_groups(), joints)
    brain = flysim.FlyBrain()
    initial = body.state()
    drive = proprioception.drive(initial)
    result = brain.run(drive=drive, steps=100, record=coupling.record(), seed=1)
    rates = coupling.pool_rates(result)
    controls = coupling.step(rates, 0.02)
    print("=== INITIAL BODY ===")
    for key in ("body_height", "body_pitch", "body_roll", "ncon", "warnings"):
        print(f"{key}: {initial[key]}")
    print("\\n=== GENERATED CONTROL SUMMARY ===")
    print("Controls generated:", len(controls))
    print("Control min/max:", min(controls.values()), max(controls.values()))
    print("\\n=== JOINT COMMANDS ===")
    for name, value in sorted(controls.items()):
        if any(part in name for part in ("coxa", "femur", "tibia", "tarsus", "adhere_claw")):
            print(f"{name}: {value:.5f}")
    print("\\n=== PASSIVE BASELINE: 0.02 seconds ===")
    for _ in range(200):
        body.step(0.0001)
    passive = body.state()
    for key in ("body_height", "body_pitch", "body_roll", "ncon", "warnings"):
        print(f"{key}: {passive[key]}")
finally:
    body.close()
