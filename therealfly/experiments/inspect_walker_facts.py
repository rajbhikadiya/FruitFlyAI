import json
from body.model import walker_facts

facts = walker_facts()

if facts is None:
    print("FlyBody walker dependencies are unavailable.")
else:
    print(json.dumps(facts, indent=2))