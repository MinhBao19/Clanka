import json
import time
from pathlib import Path

import cv2

from clanka_perception.annotation import draw_observation
from clanka_perception.pipeline import PerceptionPipeline


ROOT = Path(__file__).resolve().parent
WINDOW = "Clanka Perception"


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