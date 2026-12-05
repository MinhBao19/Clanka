import argparse
import threading
import time

from pathlib import Path

import uvicorn
import yaml

from clanka_perception.api import (
    ObservationStore,
    create_app
)

from clanka_perception.mock import (
    MockPerception
)


ROOT = Path(__file__).resolve().parent


def normalise_observation(
    observation,
    mode
):

    observation["schema_version"] = "0.4"
    observation["source"] = mode

    observation["simulated"] = (
        mode == "mock"
    )

    # Physical execution remains disabled
    # until robot-frame localisation is validated.
    observation["execution_allowed"] = False

    for obj in observation["objects"]:

        obj["simulated"] = (
            mode == "mock"
        )

        obj["execution_allowed"] = False

        obj.setdefault(
            "coordinate_frame",
            observation["coordinate_frame"]
        )

        obj.setdefault(
            "timestamp",
            observation["timestamp"]
        )

        obj.setdefault("id", None)
        obj.setdefault("base_position_m", None)
        obj.setdefault("center_position_m", None)
        obj.setdefault("top_center_m", None)
        obj.setdefault("opening_center_m", None)

    return observation


def perception_worker(
    provider,
    store,
    stop_event,
    mode,
    interval,
    preview_enabled=False,
):

    last_error = None
    while not stop_event.is_set():
        try:
            provider.start()
            while not stop_event.is_set():
                observation = provider.update()
                if observation is None:
                    if mode == "live":
                        raise RuntimeError("Camera frame unavailable")
                    stop_event.wait(0.1)
                    continue
                preview = None
                if preview_enabled:
                    from clanka_perception.preview import draw_preview

                    preview = draw_preview(provider.latest_frame.image, observation)
                store.update(normalise_observation(observation, mode), preview)
                last_error = None
                if interval > 0:
                    stop_event.wait(interval)
        except Exception as error:
            store.set_error(error)
            if str(error) != last_error:
                print(f"Perception error: {error}", flush=True)
                last_error = str(error)
        finally:
            provider.stop()
        stop_event.wait(1.0)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["mock", "live"],
        default="mock"
    )

    parser.add_argument(
        "--scenario",
        choices=list(
            MockPerception.SCENARIOS
        ),
        default="normal"
    )

    parser.add_argument(
        "--host",
        default=None
    )

    parser.add_argument(
        "--port",
        type=int,
        default=None
    )
    parser.add_argument("--camera-config", type=Path, help="Camera YAML profile for live mode")
    parser.add_argument("--calibration", type=Path, help="Measured camera JSON with optional base_from_camera")
    parser.add_argument("--preview", action="store_true", help="Serve a local annotated camera preview")

    args = parser.parse_args()

    with open(
        ROOT / "config" / "api.yaml",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)["api"]

    host = args.host or config["host"]
    port = args.port or config["port"]
    if args.preview and (args.mode != "live" or host not in {"127.0.0.1", "localhost", "::1"}):
        parser.error("--preview requires live mode and a loopback host")

    if args.mode == "mock":

        provider = MockPerception(
            scenario=args.scenario
        )

        interval = (
            1.0 / config["mock_update_hz"]
        )

    else:

        from clanka_perception.pipeline import (
            PerceptionPipeline
        )

        provider = PerceptionPipeline(
            camera_config=args.camera_config.resolve() if args.camera_config else None,
            calibration=args.calibration,
            display=False,
        )
        interval = 0.0

    store = ObservationStore()
    stop_event = threading.Event()

    worker = threading.Thread(
        target=perception_worker,
        args=(
            provider,
            store,
            stop_event,
            args.mode,
            interval,
            args.preview,
        ),
        daemon=True
    )

    app = create_app(
        store,
        mode=args.mode,
        max_age_s=config[
            "max_observation_age_s"
        ],
        preview_enabled=args.preview,
    )

    worker.start()

    try:

        uvicorn.run(
            app,
            host=host,
            port=port
        )

    finally:

        stop_event.set()
        worker.join(timeout=5.0)


if __name__ == "__main__":
    main()
