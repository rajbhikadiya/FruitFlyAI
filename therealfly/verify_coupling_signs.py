import json
from pathlib import Path
from body.mujoco_body import MujocoBody
from body.coupling import MotorMap, Coupling
from body.signs import SIGN_MAP_PATH, load_sign_map

p = SIGN_MAP_PATH if SIGN_MAP_PATH.exists() else Path("build/sign_map_current.json")
doc = load_sign_map(p)
signs = {str(k): float(v) for k, v in doc["signs"].items()}

print("Measured signs:", len(signs))
print("Calibration MuJoCo version:", doc["provenance"]["mujoco"])

body = MujocoBody(mode="force")
try:
    motor_map = MotorMap.load()
    coupling = Coupling(
        motor_map,
        body.joints(),
        signs=signs,
        signs_source=str(p.resolve()),
    )

    print("Body actuators:", body.model.nu)
    print("Activation states:", body.model.na)
    print("Body joint entries:", len(list(body.joints())))
    print("Motor map source:", motor_map.source)
    print("Motor neurons:", len(motor_map.leg_neurons))
    print(json.dumps(coupling.describe(), indent=2))

    print("\nMapped joint sign status:")
    print(json.dumps({
        name: {
            "sign": policy.sign,
            "status": "MEASURED" if name in coupling.signs else "PLACEHOLDER DEFAULT",
        }
        for name, policy in coupling.policies.items()
        if policy.mapped
    }, indent=2))
    print("\nPASS: Coupling constructed successfully.")
finally:
    body.close()
