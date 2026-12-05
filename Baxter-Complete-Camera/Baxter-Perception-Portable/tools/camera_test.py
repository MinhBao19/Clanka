import os
import argparse
import time
from pathlib import Path

import cv2
import yaml

from clanka_perception.camera import Camera


ROOT = Path(__file__).resolve().parents[1]


def load_config():
    path = Path(os.environ.get("CLANKA_CONFIG", str(ROOT / "config"))) / "camera.yaml"

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)["camera"]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default=None,
        help="Camera index, video file, stream URL or Baxter ROS topic"
    )
    parser.add_argument("--frames", type=int, help="Read this many frames without opening a window")

    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")

    config = load_config()

    if args.source is not None:
        config["source"] = (
            int(args.source)
            if args.source.isdigit()
            else args.source
        )

    camera = Camera(
        source=config["source"],
        camera_id=config["id"],
        width=config["width"],
        height=config["height"],
        fps=config["fps"],
        backend=config["backend"]
    )

    if args.frames is not None:
        with camera:
            for count in range(args.frames):
                frame = camera.read()
                if frame is None:
                    raise RuntimeError(f"Camera ended after {count} of {args.frames} requested frames")
        print(f"Read {args.frames} frames at {frame.width} × {frame.height} from {frame.camera_id}.")
        return

    print("Click the camera window to focus it.")
    print("Q / ESC: Quit")
    print("S: Save screenshot")
    print("Ctrl+C: Stop from terminal")

    previous_time = None
    fps = 0.0

    try:
        with camera:
            while True:
                frame = camera.read()

                if frame is None:
                    print("No more camera frames.")
                    break

                current_time = time.perf_counter()

                if previous_time is not None:
                    elapsed = current_time - previous_time

                    instant_fps = 1.0 / max(
                        elapsed,
                        1e-6
                    )

                    fps = (
                        instant_fps
                        if fps == 0
                        else 0.9 * fps + 0.1 * instant_fps
                    )

                previous_time = current_time

                display = frame.image.copy()

                information = [
                    f"Camera: {frame.camera_id}",
                    f"Resolution: {frame.width} x {frame.height}",
                    f"FPS: {fps:.1f}",
                    f"Frame: {frame.frame_id}"
                ]

                for i, text in enumerate(information):
                    cv2.putText(
                        display,
                        text,
                        (15, 30 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                cv2.imshow(
                    "Clanka Camera Test",
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                # Quit using Q, Shift+Q or Escape.
                if key in (ord("q"), ord("Q"), 27):
                    print("Closing camera...")
                    break

                # Quit when the window is closed manually.
                try:
                    if cv2.getWindowProperty(
                        "Clanka Camera Test",
                        cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break
                except cv2.error:
                    break

                if key in (ord("s"), ord("S")):
                    directory = ROOT / "recordings"
                    directory.mkdir(exist_ok=True)

                    filename = directory / (
                        f"frame_{time.time_ns()}.jpg"
                    )

                    if cv2.imwrite(
                        str(filename),
                        frame.image
                    ):
                        print(f"Saved: {filename}")
                    else:
                        print("Screenshot save failed.")

    except KeyboardInterrupt:
        print("\nCamera stopped by user.")

    finally:
        cv2.destroyAllWindows()
        print("Camera resources released.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Camera: {exc}") from None
