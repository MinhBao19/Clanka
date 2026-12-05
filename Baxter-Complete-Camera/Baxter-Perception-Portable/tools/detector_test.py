import os
import argparse
import json
import time
from pathlib import Path

import cv2
import yaml

from clanka_perception.camera import Camera
from clanka_perception.detector import ObjectDetector
from clanka_perception.schemas import SceneObservation


ROOT = Path(__file__).resolve().parents[1]
WINDOW_NAME = "Clanka Object Detection"

COLORS = {
    "soda_can": (255, 180, 0),
    "cup": (0, 255, 0)
}


def load_yaml(filename):
    path = Path(os.environ.get("CLANKA_CONFIG", str(ROOT / "config"))) / filename

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def draw_detection(image, detection):
    x1, y1, x2, y2 = map(
        int,
        detection.bbox_xyxy
    )

    cx, cy = map(
        int,
        detection.center_px
    )

    color = COLORS.get(
        detection.label,
        (0, 255, 255)
    )

    # Bounding box.
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    # Object centre.
    cv2.circle(
        image,
        (cx, cy),
        5,
        (0, 0, 255),
        -1
    )

    # Approximate bottom-centre pixel.
    bx, by = map(
        int,
        detection.bottom_center_px
    )

    cv2.circle(
        image,
        (bx, by),
        5,
        (255, 0, 255),
        -1
    )

    label = (
        f"{detection.label} "
        f"{detection.confidence:.2f}"
    )

    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

    cv2.putText(
        image,
        f"({cx}, {cy}) px",
        (x1, min(image.shape[0] - 10, y2 + 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1
    )


def save_observation(image, raw_image, observation):
    directory = ROOT / "recordings"
    directory.mkdir(exist_ok=True)

    name = f"detection_{time.time_ns()}"

    image_path = directory / f"{name}.jpg"
    raw_path = directory / f"{name}_raw.png"
    json_path = directory / f"{name}.json"

    cv2.imwrite(
        str(image_path),
        image
    )
    cv2.imwrite(str(raw_path), raw_image)

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            observation.to_dict(),
            file,
            indent=4
        )

    print(f"Saved image: {image_path}")
    print(f"Saved raw frame: {raw_path}")
    print(f"Saved observation: {json_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default=None,
        help="Camera index, video file, stream URL or Baxter ROS topic"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=None
    )

    parser.add_argument(
        "--device",
        default=None
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Inference input size; camera capture size stays the same"
    )
    parser.add_argument("--frames", type=int, help="Print detections for this many frames without opening a window")

    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")

    camera_config = load_yaml(
        "camera.yaml"
    )["camera"]

    detector_config = load_yaml(
        "detector.yaml"
    )["detector"]

    if args.source is not None:
        camera_config["source"] = (
            int(args.source)
            if args.source.isdigit()
            else args.source
        )

    if args.confidence is not None:
        detector_config["confidence"] = (
            args.confidence
        )

    if args.device is not None:
        detector_config["device"] = args.device

    if args.imgsz is not None:
        detector_config["image_size"] = args.imgsz

    detector = ObjectDetector.from_config(detector_config)

    camera = Camera(
        source=camera_config["source"],
        camera_id=camera_config["id"],
        width=camera_config["width"],
        height=camera_config["height"],
        fps=camera_config["fps"],
        backend=camera_config["backend"]
    )

    if args.frames is None:
        print("\nControls:")
        print("Q / ESC : Quit")
        print("S       : Save image, raw frame and JSON")
        print("J       : Print current JSON")
        print("Ctrl+C  : Stop from terminal")

    fps = 0.0
    previous_time = None

    try:
        with camera:
            while True:
                frame = camera.read()

                if frame is None:
                    if args.frames is not None:
                        raise RuntimeError(f"Camera ended before {args.frames} frames were read")
                    print("No more camera frames.")
                    break

                inference_start = time.perf_counter()

                detections = detector.detect(
                    frame.image
                )

                inference_ms = (
                    time.perf_counter()
                    - inference_start
                ) * 1000

                observation = SceneObservation(
                    camera_id=frame.camera_id,
                    timestamp=frame.timestamp,
                    frame_id=frame.frame_id,
                    image_width=frame.width,
                    image_height=frame.height,
                    detections=detections
                )

                if args.frames is not None:
                    print(json.dumps(observation.to_dict()))
                    if frame.frame_id >= args.frames:
                        break
                    continue

                current_time = time.perf_counter()

                if previous_time is not None:
                    elapsed = (
                        current_time - previous_time
                    )

                    instant_fps = (
                        1.0 / max(elapsed, 1e-6)
                    )

                    fps = (
                        instant_fps
                        if fps == 0
                        else 0.9 * fps
                        + 0.1 * instant_fps
                    )

                previous_time = current_time

                display = frame.image.copy()

                for detection in detections:
                    draw_detection(
                        display,
                        detection
                    )

                information = [
                    f"Device: {detector.device}",
                    f"FPS: {fps:.1f}",
                    f"Inference: {inference_ms:.1f} ms",
                    f"Objects: {len(detections)}",
                    "Q/ESC: Quit | S: Save | J: JSON"
                ]

                for i, text in enumerate(information):
                    cv2.putText(
                        display,
                        text,
                        (15, 25 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

                cv2.imshow(
                    WINDOW_NAME,
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break

                try:
                    if cv2.getWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break

                except cv2.error:
                    break

                if key in (ord("s"), ord("S")):
                    save_observation(
                        display,
                        frame.image,
                        observation
                    )

                if key in (ord("j"), ord("J")):
                    print(
                        json.dumps(
                            observation.to_dict(),
                            indent=4
                        )
                    )

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        cv2.destroyAllWindows()
        print("Detection test closed.")


if __name__ == "__main__":
    main()
