import sys
import numpy as np

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim
from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling, joints_from_actuators_json
from body.signs import load_signs

print("=== INITIALIZING CONTROLLED TEST ===")

brain = flysim.FlyBrain()
body = MujocoBody(mode="force", timestep_s=0.0001)

joints = joints_from_actuators_json()
coupling = Coupling(MotorMap.load(), joints, signs=load_signs())
proprioception = Proprioception(load_groups(), joints)

initial = body.state()
initial_height = initial["body_height"]
initial_pitch = initial["body_pitch"]
initial_roll = initial["body_roll"]

print("Initial height:", initial_height)
print("Initial pitch:", initial_pitch)
print("Initial roll:", initial_roll)
print("Mapped actuators:", len(coupling.mapped))

neural_state = None
elapsed = 0.0
stop_reason = "Completed test duration"

try:
    while elapsed < 0.1:
        state = body.state()
        sensory_drive = proprioception.drive(state)

        result = brain.run(
            drive=sensory_drive,
            steps=100,
            record=coupling.record(),
            state=neural_state,
            seed=1
        )

        neural_state = result["_state"]
        pool_rates = coupling.pool_rates(result)
        controls = coupling.step(pool_rates, 0.02)

    # Clamp outputs to model actuator limits.
        safe_controls = {}
        for name, value in controls.items():
            if name not in body._act_index:
                continue

            idx = body._act_index[name]
            lo, hi = body.model.actuator_ctrlrange[idx]
            safe_controls[name] = float(np.clip(value, lo, hi))

        body.set_ctrl(safe_controls)

        for _ in range(200):
            body.step(0.0001)

        elapsed += 0.02
        state = body.state()

        print(
        f"t={elapsed:.2f}s",
        f"height={state['body_height']:.5f}",
        f"pitch={state['body_pitch']:.4f}",
        f"roll={state['body_roll']:.4f}",
        f"contacts={state['ncon']}",
        f"warnings={state['warnings']}"
            )

        if state["warnings"] > 0:
            stop_reason = "MuJoCo reported a warning"
            break

        if abs(state["body_pitch"] - initial_pitch) > 0.25:
            stop_reason = "Pitch deviation exceeded 0.25 rad"
            break

        if abs(state["body_roll"] - initial_roll) > 0.25:
            stop_reason = "Roll deviation exceeded 0.25 rad"
            break

        if abs(state["body_height"] - initial_height) > 0.05:
            stop_reason = "Height deviation exceeded 0.05 cm"
            break

finally:
    body.close()

print("\n=== TEST SUMMARY ===")
print("Elapsed simulated time:", round(elapsed, 3), "seconds")
print("Stop reason:", stop_reason)
print("This is a stability diagnostic, not a walking test.")
