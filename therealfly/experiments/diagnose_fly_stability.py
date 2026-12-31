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


def print_joint_diagnostics(state):
    angles = state["joint_angles"]
    velocities = state["joint_velocities"]

    print("  Joint angles (rad):")
    for name, value in angles.items():
        print(f"    {name}: {value:+.5f}")

    if angles:
        largest_angle = max(angles.items(), key=lambda item: abs(item[1]))
        largest_velocity = max(
            velocities.items(), key=lambda item: abs(item[1])
        ) if velocities else ("none", 0.0)

        print(
            f"  Largest absolute joint angle: "
            f"{largest_angle[0]} = {largest_angle[1]:+.5f} rad"
        )
        print(
            f"  Largest absolute joint velocity: "
            f"{largest_velocity[0]} = {largest_velocity[1]:+.5f} rad/s"
        )


def main():
    print("=" * 70)
    print("FRUIT-FLY BODY STABILITY DIAGNOSTIC")
    print("=" * 70)

    brain = flysim.FlyBrain()
    body = MujocoBody(mode="force", timestep_s=PHYSICS_DT)

    motor_map = MotorMap.load()
    joints = joints_from_actuators_json()
    coupling = Coupling(motor_map, joints)

    groups = load_groups()
    proprioception = Proprioception(groups, joints)

    motor_record = coupling.record()
    brain_state = None

    print("\nConfiguration")
    print("  Neural steps per batch:", NEURAL_STEPS)
    print("  Physics steps per batch:", PHYSICS_STEPS)
    print("  Duration per batch:", BATCH_DT_S, "seconds")
    print("  Motor pools:", len(motor_record))
    print("  Mapped actuators:", coupling.describe().get("n_mapped", "unknown"))

    initial = body.state()

    print("\nInitial body state")
    print(f"  Height: {initial['body_height']:.6f} cm")
    print(f"  Pitch: {initial['body_pitch']:+.6f} rad")
    print(f"  Roll: {initial['body_roll']:+.6f} rad")
    print(f"  Forward velocity: {initial['forward_velocity']:+.6f} cm/s")
    print(f"  Contacts: {initial['ncon']}")
    print(f"  Warnings: {initial['warnings']}")

    print_joint_diagnostics(initial)

    started = time.time()

    for batch in range(BATCHES):
        body_state = body.state()
        sensory_drive = proprioception.drive(body_state)

        result = brain.run(
            drive=sensory_drive,
            steps=NEURAL_STEPS,
            record=motor_record,
            state=brain_state,
        )

        brain_state = result["_state"]

        controls = coupling.step_from_run(result, BATCH_DT_S)
        body.set_ctrl(controls)

        for _ in range(PHYSICS_STEPS):
            body.step(PHYSICS_DT)

        state = body.state()

        if controls:
            mean_abs_ctrl = sum(abs(v) for v in controls.values()) / len(controls)
            max_ctrl_name, max_ctrl_value = max(
                controls.items(), key=lambda item: abs(item[1])
            )
        else:
            mean_abs_ctrl = 0.0
            max_ctrl_name, max_ctrl_value = "none", 0.0

        print("\n" + "-" * 70)
        print(f"BATCH {batch + 1}/{BATCHES}")
        print("-" * 70)
        print(f"  Simulation time: {state['time_s']:.4f} s")
        print(f"  Height: {state['body_height']:.6f} cm")
        print(f"  Height change from initial: "
              f"{state['body_height'] - initial['body_height']:+.6f} cm")
        print(f"  Pitch: {state['body_pitch']:+.6f} rad")
        print(f"  Roll: {state['body_roll']:+.6f} rad")
        print(f"  Forward velocity: {state['forward_velocity']:+.6f} cm/s")
        print(f"  Contacts: {state['ncon']}")
        print(f"  Warnings: {state['warnings']}")
        print(f"  Mean neural firing rate: {result['_total_hz']:.3f} Hz")
        print(f"  Recorded motor pools: {len(motor_record)}")
        print(f"  Actuator commands returned: {len(controls)}")
        print(f"  Mean absolute actuator command: {mean_abs_ctrl:.5f}")
        print(f"  Largest command: {max_ctrl_name} = {max_ctrl_value:+.5f}")

        print_joint_diagnostics(state)

    final_state = body.state()

    print("\n" + "=" * 70)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 70)
    print(f"  Total simulated time: {final_state['time_s']:.4f} s")
    print(f"  Wall-clock time: {time.time() - started:.2f} s")
    print(f"  Initial height: {initial['body_height']:.6f} cm")
    print(f"  Final height: {final_state['body_height']:.6f} cm")
    print(f"  Total height change: "
          f"{final_state['body_height'] - initial['body_height']:+.6f} cm")
    print(f"  Final pitch: {final_state['body_pitch']:+.6f} rad")
    print(f"  Final roll: {final_state['body_roll']:+.6f} rad")
    print(f"  Final forward velocity: "
          f"{final_state['forward_velocity']:+.6f} cm/s")
    print(f"  Final contacts: {final_state['ncon']}")
    print(f"  Final warnings: {final_state['warnings']}")
    print(f"  Total clipped commands: {body.n_clipped}")
    print("\nDiagnostic finished. This test does not establish stable walking.")


if __name__ == "__main__":
    main()