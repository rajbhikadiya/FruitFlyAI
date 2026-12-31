
import sys

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim

from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling
from body.signs import load_signs


DT = 0.0001
CONTROL_DT = 0.010
NEURAL_STEPS = 50
DURATION_S = 1.5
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

        print("=== CLOSED-LOOP ACTUATOR DIAGNOSTICS ===")
        print("Physics timestep:", body.timestep_s)
        print("Control interval:", CONTROL_DT)
        print("Neural steps per update:", NEURAL_STEPS)
        print("Duration:", DURATION_S, "seconds")
        print("Mapped actuators:", len(coupling.mapped))
        print("Unmapped actuators:", len(coupling.unmapped))
        print("Measured signs:", len(coupling.signs))
        print("Unmeasured mapped signs:", len(coupling.signs_unmeasured))

        initial = body.state()
        print(
            "\nInitial posture:",
            {
                "height": initial["body_height"],
                "pitch": initial["body_pitch"],
                "roll": initial["body_roll"],
            },
        )

        updates = int(round(DURATION_S / CONTROL_DT))

        for update in range(updates):
            state = body.state()
            drive = proprioception.drive(state)

            result = brain.run(
                drive=drive,
                steps=NEURAL_STEPS,
                record=record,
                seed=SEED,
                state=brain_state,
            )

            brain_state = result["_state"]

            controls = coupling.step_from_run(
                result,
                dt_s=CONTROL_DT,
            )

            body.set_ctrl(controls)
            body.step(CONTROL_DT)

            if (update + 1) % 10 == 0 or update == updates - 1:
                s = body.state()

                print(
                    f"\nt={s['time_s']:.3f}s "
                    f"height={s['body_height']:.4f} "
                    f"pitch={s['body_pitch']:+.4f} "
                    f"roll={s['body_roll']:+.4f} "
                    f"forward={s['forward_velocity']:+.4f} "
                    f"contacts={s['ncon']} "
                    f"warnings={s['warnings']}"
                )

                if controls:
                    strongest = sorted(
                        controls.items(),
                        key=lambda item: abs(item[1]),
                        reverse=True,
                    )[:8]

                    print("  Strongest actuator commands:")
                    for name, value in strongest:
                        print(f"    {name:30s} {value:+.4f}")

                    print(
                        "  Command range:",
                        f"{min(controls.values()):+.4f}",
                        "to",
                        f"{max(controls.values()):+.4f}",
                    )

                print("  Control clipping count:", body.n_clipped)

        final = body.state()

        print("\n=== FINAL SUMMARY ===")
        print("Final height:", final["body_height"])
        print("Final pitch:", final["body_pitch"])
        print("Final roll:", final["body_roll"])
        print("Final forward velocity:", final["forward_velocity"])
        print("Control clipping count:", body.n_clipped)
        print("Warnings:", final["warnings"])

        print("\n=== COUPLING REPORT ===")
        print(coupling.describe())

        print("\nDiagnostic complete; stable walking is not yet established.")

    finally:
        body.close()


if __name__ == "__main__":
    main()

