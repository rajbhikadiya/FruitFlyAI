
import math

import mujoco
from body.mujoco_body import MujocoBody

DT = 0.0001
TAU = 0.010
COMMAND = 0.5
DURATION = 0.050

body = MujocoBody(mode="force", timestep_s=DT, strict=True)

try:
    # Select a leg actuator so the test uses the force-mode mapping.
    actuator_name = next(
        body.model_name
        for body.model_name in []
    ) if False else None

    actuator_name = next(
        name for name in body._act_index
        if name.startswith("coxa_T1_left")
    )
    actuator_id = body._act_index[actuator_name]

    body.set_ctrl({name: 0.0 for name in body._act_index})

    filtered = 0.0
    alpha = 1.0 - math.exp(-DT / TAU)

    print("Actuator:", actuator_name)
    print("Command:", COMMAND)
    print("Filter time constant:", TAU, "seconds")
    print("Physics timestep:", DT, "seconds")
    print()
    print("time_s,raw_command,filtered_command,expected_command")

    total_steps = round(DURATION / DT)
    report_steps = round(0.005 / DT)

    for step in range(1, total_steps + 1):
        # Keep the command at zero for the first 5 ms.
        command = 0.0 if step * DT <= 0.005 else COMMAND

        # Update the filter.
        filtered += alpha * (command - filtered)

        # Hold every actuator at zero except the selected actuator.
        body.data.ctrl[:] = 0.0
        body.data.ctrl[actuator_id] = filtered

        body.step(DT)

        if step % report_steps == 0:
            t = step * DT
            elapsed = max(0.0, t - 0.005)
            expected = (
                0.0
                if elapsed <= 0.0
                else COMMAND * (1.0 - math.exp(-elapsed / TAU))
            )
            print(
                f"{t:.4f},{command:.4f},"
                f"{filtered:.6f},{expected:.6f}"
            )

    print("\nFinal filtered command:", round(filtered, 6))
    print("Final actuator control:", round(float(body.data.ctrl[actuator_id]), 6))
    print("MuJoCo warnings:", body.state()["warnings"])

finally:
    body.close()
