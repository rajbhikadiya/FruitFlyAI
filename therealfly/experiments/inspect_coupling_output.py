import sys

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim
from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling, joints_from_actuators_json
from body.signs import load_signs

print("=== INITIALIZING ===")

brain = flysim.FlyBrain()
body = MujocoBody(mode="force", timestep_s=0.0001)

motor_map = MotorMap.load()
joints = joints_from_actuators_json()
signs = load_signs()
coupling = Coupling(motor_map, joints, signs=signs)
groups = load_groups()
proprioception = Proprioception(groups, joints)

print("Neurons:", brain.n)
print("Proprioceptive groups:", len(groups))
print("Motor pools:", len(coupling.pools))
print("Mapped actuators:", len(coupling.mapped))
print("Unmapped actuators:", len(coupling.unmapped))

state = body.state()
print("\n=== INITIAL BODY STATE ===")
print("Height:", state["body_height"])
print("Pitch:", state["body_pitch"])
print("Roll:", state["body_roll"])

print("\n=== NEURAL OUTPUT TEST ===")
sensory_drive = proprioception.drive(state)
print("Sensory drive entries:", len(sensory_drive))

result = brain.run(
drive=sensory_drive,
steps=100,
record=coupling.record(),
seed=1
)

pool_rates = coupling.pool_rates(result)
controls = coupling.step(pool_rates, 0.02)

print("Recorded motor pools:", len(pool_rates))
print("Generated controls:", len(controls))

print("\n=== SAMPLE MOTOR OUTPUTS ===")
for name, value in list(controls.items())[:15]:
    print(name, "=", round(float(value), 6))

print("\n=== TEST COMPLETE ===")
print("Generated controls were not applied to the body.")

body.close()
