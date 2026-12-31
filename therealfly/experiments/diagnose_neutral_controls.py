from body.mujoco_body import MujocoBody
from body.coupling import MotorMap, Coupling, joints_from_actuators_json
from body.signs import load_signs

body = MujocoBody(mode="force", timestep_s=0.0001)
try:
    joints = joints_from_actuators_json()
    coupling = Coupling(MotorMap.load(), joints, signs=load_signs())
    neutral = {policy.actuator: 0.0 for policy in coupling.mapped if policy.mode != "unmapped" and policy.actuator in body._act_index}
    body.set_ctrl(neutral)
    print("=== NEUTRAL-CONTROL TEST ===")
    print("Mapped controls set to zero:", len(neutral))
    for step in range(5):
        for _ in range(200):
            body.step(0.0001)
        state = body.state()
        print(f"t={(step+1)*0.02:.2f}s height={state['body_height']:.5f} pitch={state['body_pitch']:.4f} roll={state['body_roll']:.4f} contacts={state['ncon']} warnings={state['warnings']}")
finally:
    body.close()
