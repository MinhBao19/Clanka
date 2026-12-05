"""Preview the live API in its own Rerun recording for calibration checks."""

import argparse
from pathlib import Path
import sys
from time import sleep

import rerun as rr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from perception.src.clanka_perception.calibration import load_transform
from tools.digital_twin.perception_overlay import DEFAULT_SCENE_URL, PerceptionOverlay, PerceptionPoller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_SCENE_URL)
    parser.add_argument("--transform", type=Path, help="Camera optical to Baxter base 4×4 matrix in metres")
    parser.add_argument("--connect", help="Existing Rerun gRPC server URL")
    args = parser.parse_args()
    try:
        transform = load_transform(args.transform)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    with rr.RecordingStream("Clanka Live Perception") as recording, PerceptionPoller(args.url) as poller:
        if args.connect:
            recording.connect_grpc(args.connect)
        else:
            recording.spawn()
        recording.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        overlay = PerceptionOverlay(preview=True, transform=transform)
        print("Previewing live perception. The integrated twin uses its existing robot recording.", flush=True)
        try:
            while True:
                overlay.update(recording.log, poller.snapshot())
                sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            overlay.close(recording.log)
            recording.flush(timeout_sec=1)


if __name__ == "__main__":
    main()
