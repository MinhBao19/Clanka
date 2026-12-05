import json
import requests

from clanka_perception.scene_adapter import (
    to_reasoning_scene,
)

URL = "http://127.0.0.1:8003/scene"

response = requests.get(URL, timeout=5)
response.raise_for_status()

scene = response.json()
converted = to_reasoning_scene(scene)

print(json.dumps(converted, indent=4))

with open("reasoning_scene.json", "w") as file:
    json.dump(converted, file, indent=4)

print("\nSaved reasoning_scene.json")
print("Exported objects:", len(converted["objects"]))
print("Simulated:", scene.get("simulated", False))
print("Physical execution is not authorised.")