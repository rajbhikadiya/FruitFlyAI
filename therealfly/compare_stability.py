import sys

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim
from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling, joints_from_actuators_json
from body.signs import load_signs

DT = 0.0001
CHUNK_STEPS = 200
CHUNKS = 5

def run_test(mode):
    body = MujocoBody(mode="force", timestep_s=DT)

    try:
            joints = joints_from_actuators_json()
            coupling = Coupling(
                MotorMap.load(),
                joints,
                signs=load_signs()
            )

            controls = {}

            if mode == "neutral":
                controls = {
                    policy.actuator: 0.0
                    for policy in coupling.mapped
                    if policy.mode != "unmapped"
                    and policy.actuator in body._act_index
                }
                body.set_ctrl(controls)

            elif mode == "neural":
                brain = flysim.FlyBrain()
                proprioception = Proprioception(load_groups(), joints)

                initial = body.state()
                drive = proprioception.drive(initial)

                result = brain.run(
                    drive=drive,
                    steps=100,
                    record=coupling.record(),
                    seed=1
                )

                rates = coupling.pool_rates(result)
                controls = coupling.step(rates, 0.02)

                controls = {
                    name: max(
                        float(body.model.actuator_ctrlrange[
                            body._act_index[name], 0
                        ]),
                        min(
                            float(body.model.actuator_ctrlrange[
                                body._act_index[name], 1
                            ]),
                            float(value)
                        )
                    )
                    for name, value in controls.items()
                    if name in body._act_index
                }

                body.set_ctrl(controls)

            initial = body.state()

            print(f"\n--- {mode.upper()} ---")
            print(f"Controls applied: {len(controls)}")
            print(
                f"t=0.00s height={initial['body_height']:.5f} "
                f"pitch={initial['body_pitch']:.4f} "
                f"roll={initial['body_roll']:.4f} "
                f"contacts={initial['ncon']} "
                f"warnings={initial['warnings']}"
            )

            for chunk in range(CHUNKS):
                for _ in range(CHUNK_STEPS):
                    body.step(DT)

                state = body.state()

                print(
                    f"t={(chunk + 1) * 0.02:.2f}s "
                    f"height={state['body_height']:.5f} "
                    f"pitch={state['body_pitch']:.4f} "
                    f"roll={state['body_roll']:.4f} "
                    f"contacts={state['ncon']} "
                    f"warnings={state['warnings']}"
                )

    finally:
        body.close()

for mode in ("passive", "neutral", "neural"):
    run_test(mode)

print("\nComparison complete. This is a stability diagnostic, not a walking test.")
