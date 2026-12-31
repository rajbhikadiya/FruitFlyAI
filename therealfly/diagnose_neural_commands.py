import sys
import numpy as np
sys.path.insert(0, r"C:\\FruitFlyAI\\flybrain")
import flysim_fast as flysim
from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling
from body.signs import load_signs

body = MujocoBody(mode="force", timestep_s=0.0001)
try:
    joints = body.joints()
    groups = load_groups()
    proprio = Proprioception(groups, joints)
    motor_map = MotorMap.load()
    signs = load_signs()
    coupling = Coupling(motor_map, joints, signs=signs)
    brain = flysim.FlyBrain()
    state = body.state()
    drive = proprio.drive(state)
    out = brain.run(drive, steps=100, record=coupling.record(), seed=0)
    rates = coupling.pool_rates(out)
    commands = coupling.step(rates, 0.02)
    print("=== POOL FIRING RATES (Hz) ===")
    for key, value in sorted(rates.items(), key=lambda item: item[1], reverse=True)[:20]:
        print(f"{key}: {value:.3f}")
    print("\n=== RATE SUMMARY ===")
    values = np.array(list(rates.values()), dtype=float)
    print("pools:", len(values), "min:", values.min(), "median:", np.median(values), "max:", values.max())
    print("\n=== LARGEST ABSOLUTE NORMALIZED DRIVES ===")
    drives = coupling.drive(rates)
    for name, value in sorted(drives.items(), key=lambda item: abs(item[1]), reverse=True)[:20]:
        policy = coupling.policies[name]
        print(f"{name}: drive={value:+.4f}, sign={policy.sign:+.0f}, sign_source={policy.sign_source}, mode={policy.mode}")
    print("\n=== ACTUATOR COMMANDS ===")
    for name, value in sorted(commands.items(), key=lambda item: abs(item[1]), reverse=True)[:20]:
        print(f"{name}: ctrl={value:+.4f}")
finally:
    body.close()
