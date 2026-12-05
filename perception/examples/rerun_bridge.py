import time

import requests
import rerun as rr

from clanka_perception.scene_adapter import (
    to_reasoning_scene,
)


API_URL = "http://127.0.0.1:8003/scene"
UPDATE_INTERVAL = 0.2

COLORS = {
    "can": [70, 130, 240],
    "cup": [240, 240, 240],
}

previous_ids = set()

rr.init("Clanka Perception", spawn=True)

rr.log(
    "world",
    rr.ViewCoordinates.RIGHT_HAND_Z_UP,
    static=True,
)

print("Clanka perception bridge started.")
print("Press Ctrl+C to stop.")


def clear_objects():
    for object_id in previous_ids:
        rr.log(
            f"world/perception/{object_id}",
            rr.Clear(recursive=True),
        )

    previous_ids.clear()


try:
    while True:
        try:
            response = requests.get(
                API_URL,
                timeout=2,
            )
            response.raise_for_status()

            scene = response.json()
            converted = to_reasoning_scene(scene)

            current_ids = set()

            for obj in converted["objects"]:
                object_id = obj["object_id"]
                tag = obj["tag"]
                transform = obj["transform"]
                size = obj["size_m"]

                if size is None:
                    continue

                position = [
                    transform[0][3],
                    transform[1][3],
                    transform[2][3],
                ]

                half_size = [
                    dimension / 2
                    for dimension in size
                ]

                color = COLORS.get(
                    tag, [150, 150, 150]
                )

                label = object_id

                if scene.get("simulated", False):
                    label += " (MOCK)"

                rr.log(
                    f"world/perception/{object_id}",
                    rr.Boxes3D(
                        centers=[position],
                        half_sizes=[half_size],
                        colors=[color],
                        labels=[label],
                    ),
                )

                current_ids.add(object_id)

            removed_ids = previous_ids - current_ids

            for object_id in removed_ids:
                rr.log(
                    f"world/perception/{object_id}",
                    rr.Clear(recursive=True),
                )

            previous_ids = current_ids

            print(
                f"\rObjects: {len(current_ids)} | "
                f"Source: {scene.get('source')}   ",
                end="",
                flush=True,
            )

        except requests.RequestException as error:
            clear_objects()
            print(f"\nAPI unavailable: {error}")

        time.sleep(UPDATE_INTERVAL)

except KeyboardInterrupt:
    print("\nBridge stopped.")