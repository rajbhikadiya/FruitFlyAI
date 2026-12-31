import mujoco

from body.mujoco_body import MujocoBody

body = MujocoBody(
    mode="force",
    timestep_s=0.0001,
    with_floor=True,
)

try:
    model = body.model
    data = body.data

    actuator_name = "coxa_T1_left"
    actuator_id = body._act_index[actuator_name]

    target = 0.5
    duration = 0.05
    interval = 0.005

    # Start from a clean simulation state.
    body.reset()

    # Set every actuator command to zero first.
    body.set_ctrl({
        name: 0.0
        for name in body._act_index
    })

    print("NATIVE FILTER RESPONSE TEST")
    print("---------------------------")
    print("Actuator:", actuator_name)
    print("Actuator ID:", actuator_id)
    print("Filter time constant:",
          model.actuator_dynprm[actuator_id, 0], "seconds")
    print("Target command:", target)
    print()

    next_report = interval
    steps = round(duration / model.opt.timestep)

    for _ in range(steps):
        # Apply the nonzero command to one actuator.
        body.set_ctrl({actuator_name: target})
        mujoco.mj_step(model, data)

        if data.time + 1e-12 >= next_report:
            activation_id = model.actuator_actadr[actuator_id]
            activation = data.act[activation_id]

            print(
                f"time={data.time:.3f}s | "
                f"command={data.ctrl[actuator_id]:.3f} | "
                f"activation={activation:.6f}"
            )

            next_report += interval

    activation_id = model.actuator_actadr[actuator_id]
    final_activation = data.act[activation_id]

    print()
    print("Final activation:", final_activation)
    print("Target command:", target)

    if 0.0 < final_activation < target:
        print("SUCCESS: Activation responds gradually to the command.")
    else:
        print("CHECK REQUIRED: Unexpected activation response.")

finally:
    body.close()
