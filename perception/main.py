import json
import time
from pathlib import Path

import cv2

from clanka_perception.pipeline import PerceptionPipeline


ROOT = Path(__file__).resolve().parent
WINDOW = "Clanka Perception"

COLORS = {
    "soda_can": (255, 180, 0),
    "cup": (0, 255, 0)
}


def draw_observation(image, observation):

    display = image.copy()

    for obj in observation["objects"]:

        x1, y1, x2, y2 = map(
            int, obj["bbox_xyxy"]
        )

        cx, cy = map(
            int, obj["center_px"]
        )

        color = COLORS.get(
            obj["label"],
            (0, 255, 255)
        )

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.circle(
            display,
            (cx, cy),
            4,
            color,
            -1
        )

        label = (
            f"{obj.get('id') or obj['label']} "
            f"{obj['confidence']:.2f}"
        )

        cv2.putText(
            display,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        if obj["depth_valid"]:

            distance = obj["distance_m"]

            x, y, z = obj["camera_position_m"]

            details = [
                f"Distance: {distance:.3f} m",
                f"X: {x:.3f} m",
                f"Y: {y:.3f} m",
                f"Z: {z:.3f} m"
            ]

        else:
            details = [
                "Physical depth unavailable"
            ]

        for i, text in enumerate(details):

            cv2.putText(
                display,
                text,
                (x1, y2 + 20 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )

    return display


def save_observation(observation, image):

    directory = ROOT / "recordings"
    directory.mkdir(exist_ok=True)

    name = f"scene_{time.time_ns()}"

    with open(
        directory / f"{name}.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            observation,
            file,
            indent=4
        )

    cv2.imwrite(
        str(directory / f"{name}.jpg"),
        image
    )

    print(f"Saved observation: {name}")


def main():

    pipeline = PerceptionPipeline()

    config = pipeline.pipeline_config

    print("Clanka Perception started.")
    print("Q / ESC: Quit")
    print("J: Print observation")
    print("S: Save observation")
    print("Ctrl+C: Stop")

    previous_time = None
    last_print = 0.0
    fps = 0.0

    try:

        with pipeline:

            while True:

                observation = pipeline.update()

                if observation is None:
                    print("Camera frame unavailable.")
                    break

                now = time.perf_counter()

                if previous_time is not None:

                    instant_fps = 1.0 / max(
                        now - previous_time,
                        1e-6
                    )

                    fps = (
                        instant_fps
                        if fps == 0
                        else 0.9 * fps
                        + 0.1 * instant_fps
                    )

                previous_time = now

                if config["print_observations"]:

                    if (
                        now - last_print
                        >= config["print_interval_s"]
                    ):

                        print(json.dumps(
                            observation,
                            indent=4
                        ))

                        last_print = now

                if not config["display"]:
                    continue

                display = draw_observation(
                    pipeline.latest_frame.image,
                    observation
                )

                information = [
                    f"FPS: {fps:.1f}",
                    (
                        "Processing: "
                        f'{observation["processing_ms"]:.1f} ms'
                    ),
                    (
                        "Objects: "
                        f'{len(observation["objects"])}'
                    ),
                    (
                        "Calibration: "
                        + (
                            "Loaded"
                            if observation["calibration_loaded"]
                            else "Unavailable"
                        )
                    ),
                    "Q/ESC: Quit | J: JSON | S: Save"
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
                    WINDOW,
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (
                    ord("q"),
                    ord("Q"),
                    27
                ):
                    break

                if key in (ord("j"), ord("J")):
                    print(json.dumps(
                        observation,
                        indent=4
                    ))

                if key in (ord("s"), ord("S")):
                    save_observation(
                        observation,
                        display
                    )

                try:

                    if cv2.getWindowProperty(
                        WINDOW,
                        cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break

                except cv2.error:
                    break

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        cv2.destroyAllWindows()
        print("Perception closed.")


if __name__ == "__main__":
    main()