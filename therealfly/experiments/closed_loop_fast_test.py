import sys

sys.path.insert(0, r"C:\FruitFlyAI\flybrain")

import flysim_fast as flysim

from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import (
    MotorMap,
    Coupling,
    joints_from_actuators_json,
)


print("=" * 60)
print("REAL FLY BRAIN + FLYBODY CONTINUOUS CLOSED LOOP")
print("=" * 60)

# ------------------------------------------------------------
# 1. Load the real biological connectome
# ------------------------------------------------------------

print("\n[1] Loading real fly brain...")
brain = flysim.FlyBrain()
print("    Neurons:", brain.n)


# ------------------------------------------------------------
# 2. Load FlyBody physics
# ------------------------------------------------------------

print("\n[2] Loading FlyBody...")
body = MujocoBody(mode="force")
print("    Physics timestep:", body.timestep_s)


# ------------------------------------------------------------
# 3. Load proprioceptive sensory mapping
# ------------------------------------------------------------

print("\n[3] Loading proprioception...")
groups = load_groups()
joints = joints_from_actuators_json(mode="force")
proprio = Proprioception(groups, joints)

print("    Sensory channels:", len(proprio.channels))


# ------------------------------------------------------------
# 4. Load biological motor mapping
# ------------------------------------------------------------

print("\n[4] Loading motor mapping...")
motor = MotorMap.load()
coupling = Coupling(motor, joints)

print("    Motor neurons:", len(motor.neurons))
print("    Motor pools:", len(coupling.pools))
print("    Mapped joints:", len(coupling.mapped))
print("    Unmapped joints:", len(coupling.unmapped))


# ------------------------------------------------------------
# 5. Record all motor pools from the real brain
# ------------------------------------------------------------

record = {
    key: pool.index_array
    for key, pool in coupling.pools.items()
}


# ------------------------------------------------------------
# 6. IMPORTANT:
#    Persistent biological neural state
# ------------------------------------------------------------

brain_state = None


# ------------------------------------------------------------
# 7. Simulation
# ------------------------------------------------------------

cycles = 20

max_velocity = 0.0
min_height = 999.0
max_height = -999.0

print("\n" + "=" * 60)
print("STARTING CONTINUOUS BRAIN <-> BODY LOOP")
print("=" * 60)

for i in range(cycles):

    # --------------------------------------------------------
    # BODY -> SENSORY SYSTEM
    # --------------------------------------------------------

    state = body.state()

    drive = proprio.drive(state)

    # --------------------------------------------------------
    # SENSORY SYSTEM -> REAL BRAIN
    #
    # IMPORTANT:
    # Use previous _state so the 165,122 neurons continue
    # from their previous membrane potentials/refractory state.
    # --------------------------------------------------------

    result = brain.run(
        drive,
        100,
        record=record,
        state=brain_state,
    )

    # Save neural state for the NEXT cycle
    brain_state = result["_state"]

    # --------------------------------------------------------
    # REAL BRAIN -> MOTOR SYSTEM
    # --------------------------------------------------------

    ctrl = coupling.step_from_run(
        result,
        body.timestep_s,
    )

    # --------------------------------------------------------
    # MOTOR SYSTEM -> PHYSICAL BODY
    # --------------------------------------------------------

    body.set_ctrl(ctrl)

    body.step(body.timestep_s)

    # --------------------------------------------------------
    # Read new body state
    # --------------------------------------------------------

    new_state = body.state()

    velocity = new_state["forward_velocity"]
    height = new_state["body_height"]

    max_velocity = max(
        max_velocity,
        abs(velocity),
    )

    min_height = min(
        min_height,
        height,
    )

    max_height = max(
        max_height,
        height,
    )

    print(
        f"cycle {i + 1:02d} | "
        f"time={new_state['time_s']:.6f} | "
        f"velocity={velocity:.6f} | "
        f"height={height:.6f} | "
        f"spikes/s={result['_spikes_per_sec']:.2f} | "
        f"fired={len(result['_fired'])}"
    )


# ------------------------------------------------------------
# 8. Final results
# ------------------------------------------------------------

final_state = body.state()

print("\n" + "=" * 60)
print("CONTINUOUS LOOP COMPLETE")
print("=" * 60)

print("Final simulation time :", final_state["time_s"])
print("Final velocity        :", final_state["forward_velocity"])
print("Final body height     :", final_state["body_height"])
print("Maximum abs velocity  :", max_velocity)
print("Height range          :", min_height, "to", max_height)
print("Physics warnings      :", final_state["warnings"])

print("\nNeural state preserved between cycles: YES")
print("Brain neurons         :", brain.n)
print("Motor pools recorded  :", len(record))

body.close()

print("\nDONE")