
import math
import time

from body.mujoco_body import MujocoBody

DT = 0.0001
DURATION = 0.2
REPORT_EVERY = 0.02

TAU_JOINT = 0.010
TAU_ADHESION = 0.007


def run_experiment(use_filter):
    body = MujocoBody(mode="force", timestep_s=DT, strict=True)

    try:
        body.set_ctrl({name: 0.0 for name in body._act_index})

        # One filtered command value per actuator.
        filtered = body.data.ctrl.copy()

        # Identify adhesion actuators by name.
        adhesion_indices = set(body._adhesion_act)

        steps = round(DURATION / DT)
        report_steps = round(REPORT_EVERY / DT)

        print("\n" + "=" * 65)
        print("FILTER ENABLED" if use_filter else "FILTER DISABLED")
        print("=" * 65)
        print(f"Physics timestep: {DT} s")
        print(f"Simulation duration: {DURATION} s")
        print(f"Actuators: {body.model.nu}")
        print(
            f"Initial height: {body.state()['body_height']:.6f} cm"
        )

        started = time.perf_counter()

        for step in range(1, steps + 1):
            if use_filter:
                for i in range(body.model.nu):
                    tau = (
                        TAU_ADHESION
                        if i in adhesion_indices
                        else TAU_JOINT
                    )
                    alpha = 1.0 - math.exp(-DT / tau)

                    target = float(body.data.ctrl[i])
                    filtered[i] += alpha * (target - filtered[i])

                body.data.ctrl[:] = filtered

            body.step(DT)

            if step % report_steps == 0:
                state = body.state()
                print(
                    f"t={state['time_s']:.2f}s | "
                    f"height={state['body_height']:.6f} cm | "
                    f"velocity={state['forward_velocity']:.6f} cm/s | "
                    f"pitch={state['body_pitch']:.6f} rad | "
                    f"roll={state['body_roll']:.6f} rad | "
                    f"contacts={state['ncon']} | "
                    f"warnings={state['warnings']}"
                )

        state = body.state()

        print("\nFINAL SUMMARY")
        print(f"Height: {state['body_height']:.6f} cm")
        print(f"Forward velocity: {state['forward_velocity']:.6f} cm/s")
        print(f"Pitch: {state['body_pitch']:.6f} rad")
        print(f"Roll: {state['body_roll']:.6f} rad")
        print(f"Contacts: {state['ncon']}")
        print(f"Warnings: {state['warnings']}")
        print(f"Wall time: {time.perf_counter() - started:.3f} s")

    finally:
        body.close()


if __name__ == "__main__":
    run_experiment(use_filter=False)
    run_experiment(use_filter=True)
