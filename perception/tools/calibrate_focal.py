import argparse
from pathlib import Path
from statistics import median

import cv2
import yaml

from clanka_perception.camera import Camera
from clanka_perception.detector import ObjectDetector


ROOT = Path(__file__).resolve().parents[1]
WINDOW = "Clanka Focal Calibration"


def load_yaml(filename):
    with open(
        ROOT / "config" / filename,
        encoding="utf-8"
    ) as file:
        return yaml.safe_load(file)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--distance",
        type=float,
        required=True,
        help="Known optical-axis depth in metres"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=20
    )

    args = parser.parse_args()

    if args.distance <= 0 or args.samples < 1:
        parser.error("Distance and samples must be positive.")

    camera_config = load_yaml("camera.yaml")["camera"]
    config = load_yaml("detector.yaml")["detector"]
    objects = load_yaml("objects.yaml")["objects"]

    actual_height = objects["soda_can"]["height_m"]

    detector = ObjectDetector(
        model_path=config["model"],
        classes=config["classes"],
        label_map=config["label_map"],
        confidence=config["confidence"],
        iou=config["iou"],
        image_size=config["image_size"],
        device=config["device"]
    )

    camera = Camera(
        source=camera_config["source"],
        camera_id=camera_config["id"],
        width=camera_config["width"],
        height=camera_config["height"],
        fps=camera_config["fps"],
        backend=camera_config["backend"]
    )

    samples = []
    collecting = False
    resolution = None

    print("Place one can at the measured distance.")
    print("Click the camera window.")
    print("SPACE: Start collecting samples")
    print("Q / ESC: Cancel")

    try:
        with camera:
            while True:
                frame = camera.read()

                if frame is None:
                    break

                detections = detector.detect(frame.image)

                cans = [
                    d for d in detections
                    if d.label == "soda_can"
                ]

                display = frame.image.copy()

                if len(cans) == 1:
                    can = cans[0]

                    x1, y1, x2, y2 = map(
                        int, can.bbox_xyxy
                    )

                    cv2.rectangle(
                        display,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    centered = (
                        abs(can.center_px[0] - frame.width / 2)
                        < frame.width * 0.15
                    )

                    complete = (
                        x1 > 2 and y1 > 2
                        and x2 < frame.width - 2
                        and y2 < frame.height - 2
                    )

                    if collecting and centered and complete:
                        samples.append(can.height_px)

                        resolution = (
                            frame.width,
                            frame.height
                        )

                text = (
                    f"Samples: {len(samples)}/{args.samples}"
                    if collecting
                    else "SPACE to start"
                )

                cv2.putText(
                    display, text, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2
                )

                cv2.imshow(WINDOW, display)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break

                if key == 32:
                    collecting = True
                    samples.clear()

                try:
                    if cv2.getWindowProperty(
                        WINDOW, cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break
                except cv2.error:
                    break

                if len(samples) >= args.samples:
                    break

    except KeyboardInterrupt:
        print("Calibration cancelled.")

    finally:
        cv2.destroyAllWindows()

    if len(samples) < args.samples:
        print("Insufficient samples. Nothing saved.")
        return

    pixel_height = median(samples)

    focal_length = (
        args.distance * pixel_height / actual_height
    )

    depth_config = load_yaml("depth.yaml")

    depth_config["depth"].update({
        "focal_length_px": float(focal_length),
        "calibration_width": resolution[0],
        "calibration_height": resolution[1]
    })

    with open(
        ROOT / "config" / "depth.yaml",
        "w",
        encoding="utf-8"
    ) as file:
        yaml.safe_dump(
            depth_config,
            file,
            sort_keys=False
        )

    print(f"Median pixel height: {pixel_height:.2f}")
    print(f"Focal length: {focal_length:.2f} px")
    print("Saved calibration to config/depth.yaml")


if __name__ == "__main__":
    main()