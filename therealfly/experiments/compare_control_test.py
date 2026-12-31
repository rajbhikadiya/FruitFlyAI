import sys
import time
import numpy as np

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim

from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import (
    MotorMap,
    Coupling,
    joints_from_actuators_json,
)


CYCLES = 100
BRAIN_STEPS = 100


def describe(label, values):
    values = np.asarray(values, dtype=float)

    print(f"\n{label}")
    print(f"  Initial : {values[0]:.6f}")
    print(f"  Final   : {values[-1]:.6f}")
    print(f"  Minimum : {values.min():.6f}")
    print(f"  Maximum : {values.max():.6f}")
    print(f"  Range   : {np.ptp(values):.6f}")


def run_test(brain_enabled):
    body = None

    try:
        body = MujocoBody(mode="force")

        joints = joints_from_actuators_json(
            mode="force"
        )

        if brain_enabled:
            brain = flysim.FlyBrain()

            proprio = Proprioception(
                load_groups(),
                joints
            )

            motor = MotorMap.load()

            coupling = Coupling(
                motor,
                joints
            )

            record = {
                key: pool.index_array
                for key, pool in coupling.pools.items()
            }

            brain_state = None

        else:
            brain = None
            proprio = None
            coupling = None
            record = None
            brain_state = None

        heights = []
        velocities = []
        pitches = []
        rolls = []
        contacts = []
        command_maxima = []
        command_means = []

        start = time.perf_counter()

        for cycle in range(CYCLES):

            if brain_enabled:
                state = body.state()

                drive = proprio.drive(state)

                result = brain.run(
                    drive,
                    BRAIN_STEPS,
                    record=record,
                    state=brain_state
                )

                brain_state = result["_state"]

                ctrl = coupling.step_from_run(
                    result,
                    body.timestep_s
                )

            else:
                ctrl = {
                    joint["actuator"]: joint["rest"]
                    for joint in joints
                }

            if ctrl:
                command_values = np.asarray(
                    list(ctrl.values()),
                    dtype=float
                )

                command_maxima.append(
                    np.max(np.abs(command_values))
                )

                command_means.append(
                    np.mean(np.abs(command_values))
                )

            body.set_ctrl(ctrl)

            body.step(
                body.timestep_s
            )

            current = body.state()

            heights.append(
                current["body_height"]
            )

            velocities.append(
                current["forward_velocity"]
            )

            pitches.append(
                current["body_pitch"]
            )

            rolls.append(
                current["body_roll"]
            )

            contacts.append(
                current["ncon"]
            )

            if (cycle + 1) % 25 == 0:
                print(
                    f"  Cycle {cycle + 1:03d} | "
                    f"time={current['time_s']:.4f} | "
                    f"height={current['body_height']:.5f} | "
                    f"velocity={current['forward_velocity']:.5f} | "
                    f"contacts={current['ncon']}"
                )

        elapsed = time.perf_counter() - start

        print("\n" + "=" * 55)
        print(
            "BRAIN-DRIVEN TEST"
            if brain_enabled
            else "ZERO-CONTROL TEST"
        )
        print("=" * 55)

        describe("Body height", heights)
        describe("Forward velocity", velocities)
        describe("Body pitch", pitches)
        describe("Body roll", rolls)
        describe("Contact count", contacts)

        if brain_enabled:
            describe(
                "Maximum absolute actuator command per cycle",
                command_maxima
            )

            describe(
                "Mean absolute actuator command per cycle",
                command_means
            )

        print(f"\nWall time: {elapsed:.3f} seconds")
        print(
            "Physics warnings:",
            body.state()["warnings"]
        )

    finally:
        if body is not None:
            body.close()


print("=" * 55)
print("FLYBODY CONTROL COMPARISON")
print("=" * 55)

print("\nTEST 1: ZERO CONTROLS")
run_test(False)

print("\nTEST 2: BRAIN-DRIVEN CONTROLS")
run_test(True)

print("\nALL TESTS COMPLETE")