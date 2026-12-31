import sys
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

        updates = int(round(DURATION_S / CONTROL_DT))

        print("=== CLOSED-LOOP CONTROL DIAGNOSTICS ===")

        for update in range(updates):
            state = body.state()
            drive = proprioception.drive(state)

            result = brain.run(
                drive=drive,
                steps=NEURAL_STEPS,
                record=record,
                seed=1,
                state=brain_state,
            )

            brain_state = result["_state"]

            controls = coupling.step_from_run(
                result,
                dt_s=CONTROL_DT,
            )

            body.set_ctrl(controls)
            body.step(CONTROL_DT)

            if (update + 1) % 5 == 0:
                s = body.state()

                print(
                    f"t={s['time_s']:.3f}s "
                    f"height={s['body_height']:.4f} "
                    f"pitch={s['body_pitch']:+.3f} "
                    f"roll={s['body_roll']:+.3f} "
                    f"forward={s['forward_velocity']:+.3f}"
                )

                print(
                    "  control range:",
                    f"[{min(controls.values()):+.3f}, "
                    f"{max(controls.values()):+.3f}]"
                    if controls
                    else "No controls",
                )

                print(
                    "  controls:",
                    {
                        name: round(float(value), 3)
                        for name, value in controls.items()
                    },
                )

                print()

        print("=== FINAL RESULT ===")
        print("Final state:", body.state())
        print("Clipped controls:", body.n_clipped)

    finally:
        body.close()


if __name__ == "__main__":
    main()