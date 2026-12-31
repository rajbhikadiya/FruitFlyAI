from body.mujoco_body import MujocoBody

print("Creating body with native actuator filters...")

body = MujocoBody(
    mode="force",
    timestep_s=0.0001,
    with_floor=True,
)

try:
    print("\nMODEL CHECK")
    print("-----------")
    print("Bodies:", body.model.nbody)
    print("Joints:", body.model.njnt)
    print("Actuators:", body.model.nu)
    print("Activation states:", body.model.na)
    print("Timestep:", body.model.opt.timestep)

    assert body.model.nbody == 68
    assert body.model.njnt == 103
    assert body.model.nu == 78
    assert body.model.na == 78

    print("\nRESET CHECK")
    print("-----------")
    print("Initial activation values:", body.data.act[:10])
    print("Initial state:", dict(body.state()))

    print("\nCONTROL CHECK")
    print("-------------")

    body.set_ctrl({
        name: 0.0
        for name in body._act_index
    })

    body.step(0.01)

    print("Simulation time:", body.data.time)
    print("Activation values:", body.data.act[:10])
    print("Body state:", dict(body.state()))

    assert abs(body.data.time - 0.01) < 1e-9

    print("\nSUCCESS: Native-filter integration test passed.")

finally:
    body.close()