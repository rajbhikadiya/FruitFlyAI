import sys
import time
import numpy as np

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim

from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling, joints_from_actuators_json
from body.signs import load_signs

CYCLES = 10
BRAIN_STEPS = 100
NEURAL_DT_MS = 0.2
PHYSICS_DT_S = 0.0001

NEURAL_TIME_S = BRAIN_STEPS * NEURAL_DT_MS / 1000.0
PHYSICS_STEPS = round(NEURAL_TIME_S / PHYSICS_DT_S)

def main():
    body = None

    try:
        print("=" * 60)
        print("SYNCHRONIZED FRUIT FLY BRAIN-BODY TEST")
        print("=" * 60)

        print("Cycles:", CYCLES)
        print("Neurons per brain:", "165,122 (expected)")
        print("Neural steps per cycle:", BRAIN_STEPS)
        print("Neural time per cycle:", NEURAL_TIME_S, "seconds")
        print("Physics timestep:", PHYSICS_DT_S, "seconds")
        print("Physics steps per cycle:", PHYSICS_STEPS)

        body = MujocoBody(mode="force")

        if not np.isclose(body.timestep_s, PHYSICS_DT_S):
            raise RuntimeError(
                f"Expected physics timestep {PHYSICS_DT_S}, "
                f"but actual timestep is {body.timestep_s}"
            )

        brain = flysim.FlyBrain()
        joints = joints_from_actuators_json(mode="force")

        proprio = Proprioception(load_groups(), joints)
        motor_map = MotorMap.load()
        signs = load_signs()

        coupling = Coupling(
            motor_map,
            joints,
            signs=signs,
            signs_source="build/sign_map.json",
        )

        record = {
            key: pool.index_array
            for key, pool in coupling.pools.items()
        }

        print("\nBrain neurons:", brain.n)
        print("Measured actuator signs:", len(signs))
        print("Joint definitions:", len(joints))
        print("Motor pools recorded:", len(record))
        print("Mapped joints:", sum(p.mapped for p in coupling.policies.values()))
        print("Starting test...\n")

        brain_state = None
        start_wall = time.perf_counter()
        start_sim = float(body.state()["time_s"])

        for cycle in range(1, CYCLES + 1):
            body_state = body.state()
            drive = proprio.drive(body_state)

            result = brain.run(
                drive,
                BRAIN_STEPS,
                record=record,
                state=brain_state,
            )

            brain_state = result["_state"]

            ctrl = coupling.step_from_run(
                result,
                NEURAL_TIME_S,
            )

            body.set_ctrl(ctrl)
            body.step(PHYSICS_DT_S * PHYSICS_STEPS)

            state = body.state()

            sim_time = float(state["time_s"]) - start_sim

            max_ctrl = max(
                (abs(float(value)) for value in ctrl.values()),
                default=0.0,
            )

            mean_ctrl = (
                float(np.mean([abs(float(value)) for value in ctrl.values()]))
                if ctrl else 0.0
            )

            print(
                f"Cycle {cycle:02d}/{CYCLES} | "
                f"time={sim_time:.4f}s | "
                f"height={float(state['body_height']):.5f} | "
                f"velocity={float(state['forward_velocity']):.5f} | "
                f"contacts={int(state['ncon'])} | "
                f"actuators={len(ctrl)} | "
                f"max_ctrl={max_ctrl:.4f} | "
                f"mean_ctrl={mean_ctrl:.4f}"
            )

        final_state = body.state()
        total_sim = float(final_state["time_s"]) - start_sim
        total_wall = time.perf_counter() - start_wall

        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)
        print(f"Simulated time: {total_sim:.6f} seconds")
        print(f"Wall-clock time: {total_wall:.3f} seconds")
        if total_wall > 0:
            print(f"Real-time ratio: {total_sim / total_wall:.6f}x")
        print(f"Final height: {float(final_state['body_height']):.6f}")
        print(f"Final velocity: {float(final_state['forward_velocity']):.6f}")
        print(f"Final contacts: {int(final_state['ncon'])}")
        print(f"Physics warnings: {final_state['warnings']}")
        print("Neural state preserved:", brain_state is not None)
        print("\nNote: synchronization alone does not prove biological walking.")

    finally:
        if body is not None:
            body.close()

if __name__ == "__main__":
    main()
