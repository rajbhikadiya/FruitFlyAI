from body.mujoco_body import MujocoBody

body = MujocoBody(
    mode="force",
    timestep_s=0.0001,
)

try:
    model = body.model

    print("=" * 75)
    print("LEG ACTUATOR CONFIGURATION")
    print("=" * 75)

    for name, actuator_id in body._act_index.items():
        if not any(
            part in name.lower()
            for part in ("coxa", "femur", "tibia", "tarsus")
        ):
            continue

        print(f"\n{name} (ID {actuator_id})")
        print("  Transmission type:", model.actuator_trntype[actuator_id])
        print("  Transmission target:", model.actuator_trnid[actuator_id])
        print("  Control range:", model.actuator_ctrlrange[actuator_id])
        print("  Force range:", model.actuator_forcerange[actuator_id])
        print("  Gain parameters:", model.actuator_gainprm[actuator_id][:3])
        print("  Bias parameters:", model.actuator_biasprm[actuator_id][:3])

finally:
    body.close()