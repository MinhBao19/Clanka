import json
import time
from pathlib import Path

import cv2
import yaml

from clanka_perception.camera import Camera
from clanka_perception.detector import ObjectDetector
from clanka_perception.depth.geometric import (
    GeometricDepthEstimator
)


ROOT = Path(__file__).resolve().parents[1]
WINDOW = "Clanka Distance Estimation"


def load_yaml(filename):
    with open(
        ROOT / "config" / filename,
        encoding="utf-8"
    ) as file:
        return yaml.safe_load(file)


def main():
    cam = load_yaml("camera.yaml")["camera"]
    det = load_yaml("detector.yaml")["detector"]
    dep = load_yaml("depth.yaml")["depth"]
    objects = load_yaml("objects.yaml")["objects"]

    estimator = GeometricDepthEstimator(
        focal_length_px=dep["focal_length_px"],
        calibration_width=dep["calibration_width"],
        calibration_height=dep["calibration_height"],
        objects=objects,
        min_bbox_height_px=dep["min_bbox_height_px"],
        min_depth_m=dep["min_depth_m"],
        max_depth_m=dep["max_depth_m"]
    )

    detector = ObjectDetector(
        model_path=det["model"],
        classes=det["classes"],
        label_map=det["label_map"],
        confidence=det["confidence"],
        iou=det["iou"],
        image_size=det["image_size"],
        device=det["device"]
    )

    camera = Camera(
        source=cam["source"],
        camera_id=cam["id"],
        width=cam["width"],
        height=cam["height"],
        fps=cam["fps"],
        backend=cam["backend"]
    )

    print("Q / ESC: Quit")
    print("J: Print observation")
    print("S: Save observation")

    try:
        with camera:
            while True:
                frame = camera.read()

                if frame is None:
                    break

                detections = detector.detect(frame.image)
                display = frame.image.copy()

                observation = {
                    "schema_version": "0.2",
                    "camera_id": frame.camera_id,
                    "timestamp": frame.timestamp,
                    "frame_id": frame.frame_id,
                    "coordinate_frame": "camera_optical",
                    "units": "metres",
                    "position_valid": False,
                    "objects": []
                }

                for detection in detections:

                    estimate = estimator.estimate(
                        detection,
                        frame.width,
                        frame.height
                    )

                    obj = detection.to_dict()
                    obj.update(estimate.to_dict())

                    obj["position_valid"] = False
                    obj["dimensions"] = objects.get(
                        detection.label
                    )

                    observation["objects"].append(obj)

                    x1, y1, x2, y2 = map(
                        int, detection.bbox_xyxy
                    )

                    color = (
                        (0, 255, 0)
                        if estimate.valid
                        else (0, 165, 255)
                    )

                    cv2.rectangle(
                        display,
                        (x1, y1),
                        (x2, y2),
                        color, 2
                    )

                    if estimate.valid:
                        text = (
                            f"{detection.label} "
                            f"{estimate.distance_m * 100:.1f} cm"
                        )
                    else:
                        text = (
                            f"{detection.label}: "
                            f"{estimate.reason}"
                        )

                    cv2.putText(
                        display,
                        text,
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2
                    )

                cv2.imshow(WINDOW, display)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break

                if key in (ord("j"), ord("J")):
                    print(json.dumps(
                        observation, indent=4
                    ))

                if key in (ord("s"), ord("S")):
                    directory = ROOT / "recordings"
                    directory.mkdir(exist_ok=True)

                    name = f"distance_{time.time_ns()}"

                    cv2.imwrite(
                        str(directory / f"{name}.jpg"),
                        display
                    )

                    with open(
                        directory / f"{name}.json",
                        "w",
                        encoding="utf-8"
                    ) as file:
                        json.dump(
                            observation, file, indent=4
                        )

                    print(f"Saved {name}")

                try:
                    if cv2.getWindowProperty(
                        WINDOW, cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break
                except cv2.error:
                    break

    except KeyboardInterrupt:
        print("Stopped by user.")

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()