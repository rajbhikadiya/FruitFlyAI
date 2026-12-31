
import time
from body.mujoco_body import MujocoBody

DT = 0.0001
DURATION_S = 0.2
TOTAL_STEPS = round(DURATION_S / DT)

body = MujocoBody(
    mode="force",
    timestep_s=DT,
)

try:
    # Explicitly set all 78 actual actuators to zero.
    zero_ctrl = {
        actuator_name: 0.0
        for actuator_name in body._act_index
    }

    body.set_ctrl(zero_ctrl)

    print("=" * 65)
    print("ZERO-CONTROL BASELINE TEST")
    print("=" * 65)
    print("Actual actuators:", body.model.nu)
    print("Actuators explicitly set to zero:", len(zero_ctrl))
    print("Physics timestep:", DT, "seconds")
    print("Simulation duration:", DURATION_S, "seconds")
    print("Physics steps:", TOTAL_STEPS)

    initial = body.state()

    print("\nInitial state:")
    print("  Body height:", initial["body_height"])
    print("  Forward velocity:", initial["forward_velocity"])
    print("  Pitch:", initial["body_pitch"])
    print("  Roll:", initial["body_roll"])
    print("  Contacts:", initial["ncon"])

    start = time.perf_counter()

    report_steps = round(0.02 / DT)

    for step in range(1, TOTAL_STEPS + 1):
        # Keep every actuator explicitly at zero.
        body.set_ctrl(zero_ctrl)
        body.step(DT)

        if step % report_steps == 0:
            state = body.state()

            print(
                f"\nt={step * DT:.2f}s"
                f" | height={state['body_height']:.6f} m"
                f" | velocity={state['forward_velocity']:.6f} m/s"
                f" | pitch={state['body_pitch']:.6f}"
                f" | roll={state['body_roll']:.6f}"
                f" | contacts={state['ncon']}"
                f" | warnings={state['warnings']}"
            )

    final = body.state()
    elapsed = time.perf_counter() - start

    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)
    print("Initial height:", initial["body_height"])
    print("Final height:", final["body_height"])
    print("Height change:", final["body_height"] - initial["body_height"])
    print("Final forward velocity:", final["forward_velocity"])
    print("Final pitch:", final["body_pitch"])
    print("Final roll:", final["body_roll"])
    print("Final contacts:", final["ncon"])
    print("Final warnings:", final["warnings"])
    print("Wall-clock time:", round(elapsed, 3), "seconds")
    print("\nTest completed.")

finally:
    body.close()

