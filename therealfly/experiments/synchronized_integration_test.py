import sys
import time

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim
from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling, joints_from_actuators_json

NEURAL_STEPS = 100
PHYSICS_STEPS = 200
BATCHES = 5
PHYSICS_DT = 0.0001
NEURAL_DT_MS = 0.2
BATCH_DT_S = NEURAL_STEPS * NEURAL_DT_MS / 1000.0


def main():
    print("=" * 60)
    print("SYNCHRONIZED FRUIT-FLY BRAIN + BODY TEST")
    print("=" * 60)

    brain = flysim.FlyBrain()
    body = MujocoBody(mode="force", timestep_s=PHYSICS_DT)

    motor_map = MotorMap.load()
    joints = joints_from_actuators_json()
    coupling = Coupling(motor_map, joints)

    groups = load_groups()
    proprioception = Proprioception(groups, joints)

    motor_record = coupling.record()
    brain_state = None

    print("Brain initialized.")
    print("Body initialized.")
    print("Proprioception initialized.")
    print("Motor pools recorded:", len(motor_record))
    print("Mapped actuators:", coupling.describe().get("n_mapped", "unknown"))
    print("Neural batch duration:", BATCH_DT_S, "seconds")
    print("Physics batch duration:", PHYSICS_STEPS * PHYSICS_DT, "seconds")

    initial_state = body.state()
    print("\nInitial body state:")
    print("Height (cm):", initial_state["body_height"])
    print("Forward velocity (cm/s):", initial_state["forward_velocity"])
    print("Contacts:", initial_state["ncon"])

    start = time.time()

    for batch in range(BATCHES):
        # Convert the current body state into sensory-neuron drive.
        body_state = body.state()
        sensory_drive = proprioception.drive(body_state)

        # Run the neural network and preserve its state.
        run_result = brain.run(
            drive=sensory_drive,
            steps=NEURAL_STEPS,
            record=motor_record,
            state=brain_state,
        )
        brain_state = run_result["_state"]

        # Convert recorded motor-neuron firing rates into actuator controls.
        controls = coupling.step_from_run(run_result, BATCH_DT_S)
        body.set_ctrl(controls)

        # Advance the physical body by the same duration as the neural batch.
        for _ in range(PHYSICS_STEPS):
            body.step(PHYSICS_DT)

        state = body.state()

        print(
            f"Batch {batch + 1}/{BATCHES} | "
            f"Physics time: {state['time_s']:.4f} s | "
            f"Height: {state['body_height']:.5f} cm | "
            f"Forward velocity: {state['forward_velocity']:.5f} cm/s | "
            f"Contacts: {state['ncon']} | "
            f"Warnings: {state['warnings']} | "
            f"Mean neural rate: {run_result['_total_hz']:.3f} Hz"
        )

    elapsed = time.time() - start
    final_state = body.state()

    print("\n" + "=" * 60)
    print("TEST COMPLETED")
    print("=" * 60)
    print("Simulated physics time:", final_state["time_s"], "seconds")
    print("Wall-clock time:", round(elapsed, 2), "seconds")
    print("Final height (cm):", final_state["body_height"])
    print("Final forward velocity (cm/s):", final_state["forward_velocity"])
    print("Final contacts:", final_state["ncon"])
    print("Final warnings:", final_state["warnings"])


if __name__ == "__main__":
    main()