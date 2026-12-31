import json
from pathlib import Path

files = [
    "therealfly/build/cord_rhythm.json",
    "therealfly/build/cord_v2_rhythm.json",
    "therealfly/build/cord_v3_rhythm.json",
    "therealfly/build/reflex_openloop.json",
    "therealfly/build/openloop_v3_summary.json",
    "flybrain/build/plume_experiment.json",
    "flybrain/build/backroom_screen.json",
    "flybrain/build/backroom_screen_shock.json",
    "flybrain/build/backroom_screen_sugar.json",
]

def inspect(obj, prefix="", depth=0):
    if depth > 2:
        return

    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key

            if isinstance(value, (dict, list)):
                print(f"{path}: [{type(value).__name__}, {len(value)} items]")
                if key.lower() in (
                    "summary", "verdicts", "constants",
                    "run", "protocol", "arms", "closed_loop",
                    "coins", "blank", "mb", "results"
                ):
                    inspect(value, path, depth + 1)
            else:
                print(f"{path}: {value}")

    elif isinstance(obj, list):
        for i, value in enumerate(obj[:5]):
            inspect(value, f"{prefix}[{i}]", depth + 1)

for filename in files:
    path = Path(filename)
    print("\n" + "=" * 65)
    print(filename)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        inspect(data)
    except Exception as error:
        print("ERROR:", error)
