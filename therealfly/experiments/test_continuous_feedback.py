
import sys
import math

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim

from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling
from body.signs import load_signs


DT = 0.0001
CONTROL_DT = 0.010
NEURAL_STEPS = 100
DURATION_S = 0.5
SEED = 1


def main():
    body = MujocoBody(mode="force", timestep_s=DT)

    try:
        joints = body.joints()
        brain = flysim.FlyBrain()

        proprioception = Proprioception(
            load_groups(),
            joints,
        )

        coupling = Coupling(
            MotorMap.load(),
            joints,
            signs=load_signs(),
        )

        brain_state = None
        record = coupling.record()

        print("=== CONTINUOUS CLOSED-LOOP TEST ===")
        print("Physics timestep:", body.timestep_s)
        print("Control interval:", CONTROL_DT)
        print("Neural steps per update:", NEURAL_STEPS)
        print("Duration:", DURATION_S, "seconds")
        print("Initial state:", {
            "height": body.state()["body_height"],
            "pitch": body.state()["body_pitch"],
            "roll": body.state()["body_roll"],
        })

        print("\n=== RUNNING ===")

        updates = int(round(DURATION_S / CONTROL_DT))

        for update in range(updates):
            # Read the latest body state.
            state = body.state()

            # Convert current joint positions, velocities and contacts
            # into sensory input for the neural network.
            drive = proprioception.drive(state)

            # Continue the neural simulation from its previous state.
            result = brain.run(
                drive=drive,
                steps=NEURAL_STEPS,
                record=record,
                seed=SEED,
                state=brain_state,
            )

            brain_state = result["_state"]

            # Convert motor-neuron activity into actuator commands.
            controls = coupling.step_from_run(
                result,
                dt_s=CONTROL_DT,
            )

            body.set_ctrl(controls)

            # Advance the physical model by 10 ms.
            body.step(CONTROL_DT)

            if (update + 1) % 10 == 0 or update == updates - 1:
                s = body.state()

                print(
                    f"t={s['time_s']:.3f}s "
                    f"height={s['body_height']:.4f} "
                    f"pitch={s['body_pitch']:+.4f} "
                    f"roll={s['body_roll']:+.4f} "
                    f"forward={s['forward_velocity']:+.4f} "
                    f"contacts={s['ncon']} "
                    f"warnings={s['warnings']}"
                )

        final = body.state()

        print("\n=== SUMMARY ===")
        print("Updates:", updates)
        print("Final height:", final["body_height"])
        print("Final pitch:", final["body_pitch"])
        print("Final roll:", final["body_roll"])
        print("Final forward velocity:", final["forward_velocity"])
        print("Control values clipped:", body.n_clipped)
        print("Warnings:", final["warnings"])
        print("\nDiagnostic complete; this does not yet establish walking.")

    finally:
        body.close()


if __name__ == "__main__":
    main()

