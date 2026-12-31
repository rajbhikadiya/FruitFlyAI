import mujoco

from body.mujoco_body import xml_path


ADHESION_ACTUATORS = {
    "adhere_labrum_left",
    "adhere_labrum_right",
    "adhere_claw_T1_left",
    "adhere_claw_T1_right",
    "adhere_claw_T2_left",
    "adhere_claw_T2_right",
    "adhere_claw_T3_left",
    "adhere_claw_T3_right",
}


def load_native_filter_model(with_floor=True, timestep_s=None):
    """Load the FlyBody model with native MuJoCo actuator filters."""

    xml_file = xml_path(with_floor=with_floor)
    spec = mujoco.MjSpec.from_file(str(xml_file))

    for actuator in spec.actuators:
        name = actuator.name or ""

        actuator.dyntype = mujoco.mjtDyn.mjDYN_FILTER

        if name in ADHESION_ACTUATORS:
            actuator.dynprm[0] = 0.007
        else:
            actuator.dynprm[0] = 0.010

    model = spec.compile()

    if timestep_s is not None:
        model.opt.timestep = float(timestep_s)

    if model.nu != 78 or model.na != 78:
        raise RuntimeError(
            f"Unexpected model dimensions: nu={model.nu}, na={model.na}"
        )

    for i in range(model.nu):
        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            i,
        )

        expected_tau = (
            0.007 if name in ADHESION_ACTUATORS else 0.010
        )

        actual_tau = float(model.actuator_dynprm[i, 0])

        if abs(actual_tau - expected_tau) > 1e-9:
            raise RuntimeError(
                f"Incorrect filter for {name}: {actual_tau}"
            )

    return model