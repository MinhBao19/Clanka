"""Export a fresh Baxter-base scene for offline reasoning."""

import argparse
import json
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8003/reasoning-scene")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        response = requests.get(args.url, timeout=2)
        response.raise_for_status()
        scene = response.json()
        if scene.get("frame_id") != "base" or scene.get("execution_allowed") is not False:
            raise ValueError("Expected a Baxter-base reasoning scene from live perception")
        data = json.dumps(scene, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(data)
        else:
            print(data, end="")
    except (OSError, requests.RequestException, ValueError) as exc:
        parser.exit(1, f"Could not export the live scene: {exc}\n")


if __name__ == "__main__":
    main()
