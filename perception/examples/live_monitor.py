import argparse
import time
import requests

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8001"
    )

    args = parser.parse_args()
    url = args.url.rstrip("/")

    previous_frame = None

    print("Clanka Perception Monitor")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:

            try:
                response = requests.get(
                    f"{url}/scene",
                    timeout=3
                )

                response.raise_for_status()
                scene = response.json()

                frame_id = scene["frame_id"]

                # Avoid processing the same frame twice.
                if frame_id == previous_frame:
                    time.sleep(0.2)
                    continue

                previous_frame = frame_id

                print(
                    f"\nFrame: {frame_id} | "
                    f"Source: {scene['source']} | "
                    f"Age: {scene['age_s']:.2f}s"
                )

                print(
                    f"Objects: {len(scene['objects'])}"
                )

                for obj in scene["objects"]:

                    print(
                        f"  {obj['label']} | "
                        f"Confidence: "
                        f"{obj['confidence']:.2f}"
                    )

                    if obj.get("center_px") is not None:
                        print(
                            "    Pixel centre:",
                            obj["center_px"]
                        )

                    if obj.get("position_valid"):
                        print(
                            "    Physical centre:",
                            obj.get("center_position_m")
                        )
                    else:
                        print(
                            "    Physical position unavailable"
                        )

                if scene["simulated"]:
                    print("SIMULATION ONLY")

            except requests.RequestException as error:
                print(f"Service unavailable: {error}")
                previous_frame = None

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nMonitor stopped.")

if __name__ == "__main__":
    main()