import sys
import time

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim

from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import (
    MotorMap,
    Coupling,
    joints_from_actuators_json,
)
from body.signs import load_signs


print("=" * 70)
print("REAL FLY BRAIN + FLYBODY LONG CLOSED-LOOP TEST")
print("=" * 70)


# ============================================================
# 1. REAL FLY BRAIN
# ============================================================

print("\n[1] Loading real fly brain...")

brain = flysim.FlyBrain()

print(f"    Neurons: {brain.n}")


# ============================================================
# 2. FLYBODY
# ============================================================

print("\n[2] Loading FlyBody...")

body = MujocoBody(mode="force")

print(f"    Physics timestep: {body.timestep_s}")


# ============================================================
# 3. PROPRIOCEPTION
# ============================================================

print("\n[3] Loading proprioception...")

groups = load_groups()

joints = joints_from_actuators_json(
    mode="force"
)

proprio = Proprioception(
    groups,
    joints
)

print(
    f"    Sensory channels: {len(proprio.groups)}"
)


# ============================================================
# 4. MOTOR MAPPING
# ============================================================

print("\n[4] Loading motor mapping...")

motor = MotorMap.load()

coupling = Coupling(
    motor,
    joints,
    signs=load_signs()
)

print(
    f"    Motor neurons: {len(motor.neurons)}"
)

print(
    f"    Motor pools: {len(coupling.pools)}"
)

print(
    f"    Mapped joints: {len(coupling.mapped)}"
)

print(
    f"    Unmapped joints: {len(coupling.unmapped)}"
)


# ============================================================
# 5. MOTOR RECORDING
# ============================================================

record = {
    key: pool.index_array
    for key, pool in coupling.pools.items()
}


# ============================================================
# 6. CONTINUOUS STATE
# ============================================================

brain_state = None


# ============================================================
# 7. SIMULATION PARAMETERS
# ============================================================

# Each cycle = 100 neural steps
#
# FlyBrain dt = 0.2 ms
#
# Therefore:
#
# 100 steps = 20 ms neural time
#
# But FlyBody timestep = 0.1 ms.
#
# We therefore keep the original architecture here and
# advance the body once per brain cycle exactly as before.

cycles = 500

print("\n" + "=" * 70)
print("STARTING LONG CLOSED LOOP")
print("=" * 70)

print(f"Cycles: {cycles}")
print(
    f"Expected simulation time: "
    f"{cycles * 0.020:.4f} seconds"
)


# ============================================================
# 8. STATISTICS
# ============================================================

velocities = []
heights = []
spikes = []
fired_counts = []
times = []

max_abs_velocity = 0.0
max_height = -float("inf")
min_height = float("inf")

start_wall = time.perf_counter()


# ============================================================
# 9. CLOSED LOOP
# ============================================================

try:

    for i in range(cycles):

        # ----------------------------------------------------
        # BODY -> SENSORY
        # ----------------------------------------------------

        state = body.state()

        drive = proprio.drive(state)


        # ----------------------------------------------------
        # SENSORY -> REAL BRAIN
        # ----------------------------------------------------

        result = brain.run(
            drive,
            100,
            record=record,
            state=brain_state
        )


        # ----------------------------------------------------
        # PRESERVE NEURAL STATE
        # ----------------------------------------------------

        brain_state = result["_state"]


        # ----------------------------------------------------
        # BRAIN -> MOTOR POOLS -> ACTUATORS
        # 100 neural steps * 0.2 ms = 20 ms = CONTROL_DT
        # ----------------------------------------------------

        control_dt_s = 0.020
        ctrl = coupling.step_from_run(
            result,
            control_dt_s
        )


        # ----------------------------------------------------
        # ACTUATORS -> PHYSICS (synchronized to 20 ms)
        # ----------------------------------------------------

        body.set_ctrl(ctrl)

        body.step(
            control_dt_s
        )


        # ----------------------------------------------------
        # MEASURE NEW BODY STATE
        # ----------------------------------------------------

        new_state = body.state()

        velocity = float(
            new_state["forward_velocity"]
        )

        height = float(
            new_state["body_height"]
        )

        sim_time = float(
            new_state["time_s"]
        )

        spike_rate = float(
            result["_spikes_per_sec"]
        )

        fired = len(
            result["_fired"]
        )


        # ----------------------------------------------------
        # SAVE STATISTICS
        # ----------------------------------------------------

        velocities.append(
            velocity
        )

        heights.append(
            height
        )

        spikes.append(
            spike_rate
        )

        fired_counts.append(
            fired
        )

        times.append(
            sim_time
        )


        max_abs_velocity = max(
            max_abs_velocity,
            abs(velocity)
        )

        max_height = max(
            max_height,
            height
        )

        min_height = min(
            min_height,
            height
        )


        # ----------------------------------------------------
        # PRINT EVERY 10 CYCLES
        # ----------------------------------------------------

        if (
            (i + 1) % 10 == 0
            or i == 0
        ):

            print(
                f"cycle {i + 1:04d} | "
                f"time={sim_time:.6f} | "
                f"velocity={velocity:.6f} | "
                f"height={height:.6f} | "
                f"spikes/s={spike_rate:.2f} | "
                f"fired={fired}"
            )


finally:

    body.close()


# ============================================================
# 10. FINAL RESULTS
# ============================================================

wall_time = (
    time.perf_counter()
    - start_wall
)

print("\n" + "=" * 70)
print("LONG CLOSED LOOP COMPLETE")
print("=" * 70)

print(
    f"Simulation time      : {times[-1]:.6f} s"
)

print(
    f"Wall-clock time      : {wall_time:.3f} s"
)

print(
    f"Real-time ratio      : "
    f"{times[-1] / wall_time:.6f}x"
)

print(
    f"Final velocity       : "
    f"{velocities[-1]:.6f}"
)

print(
    f"Maximum abs velocity : "
    f"{max_abs_velocity:.6f}"
)

print(
    f"Final body height    : "
    f"{heights[-1]:.6f}"
)

print(
    f"Minimum body height  : "
    f"{min_height:.6f}"
)

print(
    f"Maximum body height  : "
    f"{max_height:.6f}"
)

print(
    f"Height change        : "
    f"{heights[-1] - heights[0]:.6f}"
)

print(
    f"Maximum spike rate   : "
    f"{max(spikes):.2f} spikes/s"
)

print(
    f"Minimum spike rate   : "
    f"{min(spikes):.2f} spikes/s"
)

print(
    f"Maximum fired neurons: "
    f"{max(fired_counts)}"
)

print(
    f"Neural state preserved: YES"
)

print(
    f"Brain neurons         : {brain.n}"
)

print(
    f"Motor pools recorded  : {len(record)}"
)

print(
    f"Physics warnings      : "
    f"{new_state['warnings']}"
)

print("\nDONE")