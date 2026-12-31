import sys

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim

from body.mujoco_body import MujocoBody
from body.coupling import (
    MotorMap,
    Coupling,
    joints_from_actuators_json,
)

print("=" * 60)
print("FLYBODY STABILITY DIAGNOSTICS")
print("=" * 60)

body = None

try:
    # 1. Load the actual connectome.
    print("\n[1] Loading brain...")
    brain = flysim.FlyBrain()
    print("Neurons:", brain.n)

    # 2. Load the body.
    print("\n[2] Loading body...")
    body = MujocoBody(mode="force")

    print("Physics timestep:", body.timestep_s)

    # 3. Inspect initial state.
    print("\n[3] Initial body state...")
    state = body.state()

    for key in (
        "body_height",
        "body_pitch",
        "body_roll",
        "forward_velocity",
        "time_s",
        "ncon",
        "warnings",
    ):
        print(f"{key}: {state[key]}")

    # 4. Inspect actuator definitions.
    print("\n[4] Actuator definitions...")

    joints = joints_from_actuators_json(
        mode="force"
    )

    print("Joint definitions:", len(joints))

    for joint in joints[:10]:
        print(
            joint["name"],
            "| actuator =", joint["actuator"],
            "| range =", joint["ctrl_range"],
            "| gain =", joint["gain"],
        )

    # 5. Inspect motor mapping.
    print("\n[5] Motor mapping...")

    motor = MotorMap.load()

    coupling = Coupling(
        motor,
        joints
    )

    print("Motor neurons:", len(motor.neurons))
    print("Motor pools:", len(coupling.pools))
    print("Mapped joints:", len(coupling.mapped))
    print("Unmapped joints:", len(coupling.unmapped))

    # 6. Check body movement with zero controls.
    print("\n[6] Zero-control physics test...")
    print("This test does not run the brain.")

    zero_ctrl = {
        joint["actuator"]: joint["rest"]
        for joint in joints
    }

    body.set_ctrl(zero_ctrl)

    for i in range(100):
        body.step(body.timestep_s)

        if (i + 1) % 20 == 0:
            state = body.state()

            print(
                f"step={i + 1:03d} | "
                f"time={state['time_s']:.6f} | "
                f"height={state['body_height']:.6f} | "
                f"velocity={state['forward_velocity']:.6f} | "
                f"contacts={state['ncon']} | "
                f"warnings={state['warnings']}"
            )

    print("\nDiagnostic completed.")

finally:
    if body is not None:
        body.close()