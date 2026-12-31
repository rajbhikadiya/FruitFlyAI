import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flybrain"))
import flysim_fast as flysim
from body.mujoco_body import MujocoBody
from body.proprioception import load_groups, Proprioception
from body.coupling import MotorMap, Coupling
from body.signs import load_signs

N_WINDOWS = 10
STEPS_PER_WINDOW = 100  # 100 * 0.2 ms = 20 ms per window (200 ms total)

body = MujocoBody(mode="force", timestep_s=0.0001)
try:
    joints = body.joints()
    groups = load_groups()
    proprio = Proprioception(groups, joints)
    coupling = Coupling(MotorMap.load(), joints, signs=load_signs())
    brain = flysim.FlyBrain()
    drive = proprio.drive(body.state())
    record = coupling.record()

    window_rates = {key: [] for key in sorted(coupling.pools)}
    brain_state = None
    for _ in range(N_WINDOWS):
        out = brain.run(drive, steps=STEPS_PER_WINDOW, record=record, seed=0, state=brain_state)
        brain_state = out["_state"]
        pool_hz = coupling.pool_rates(out)
        for key, hz in pool_hz.items():
            window_rates[key].append(float(hz))

    print("=== FIRING RATES BY 100-STEP (20 ms) TIME WINDOW ===")
    ranked = sorted(
        window_rates.items(),
        key=lambda kv: max(kv[1], default=0.0),
        reverse=True,
    )
    shown = 0
    for key, rates in ranked:
        if max(rates, default=0.0) >= 50.0 or shown < 10:
            print(key + ": " + ", ".join(f"{x:.1f} Hz" for x in rates))
            shown += 1
    print("\nEach value is the pool-mean firing rate for a sequential 100-step (20 ms) brain window.")
    print("No actuator commands were applied to the body.")
finally:
    body.close()
