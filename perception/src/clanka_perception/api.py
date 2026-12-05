import time
import threading

from copy import deepcopy

from fastapi import FastAPI, HTTPException


class ObservationStore:

    def __init__(self):
        self._lock = threading.Lock()
        self._observation = None
        self._error = None

    def update(self, observation):

        with self._lock:
            self._observation = deepcopy(
                observation
            )
            self._error = None

    def get(self):

        with self._lock:
            return deepcopy(
                self._observation
            )

    def set_error(self, error):

        with self._lock:
            self._error = str(error)
            self._observation = None

    def get_error(self):

        with self._lock:
            return self._error


def create_app(
    store,
    mode="mock",
    max_age_s=2.0
):

    app = FastAPI(
        title="Clanka Perception API",
        version="0.4.0",
        description=(
            "Environmental observations "
            "for the Clanka robotics system"
        )
    )

    def get_fresh_scene():

        observation = store.get()

        if observation is None:
            raise HTTPException(
                status_code=503,
                detail="No observation available"
            )

        age = max(
            0.0,
            time.time() - observation["timestamp"]
        )

        if age > max_age_s:
            raise HTTPException(
                status_code=503,
                detail="Observation is stale"
            )

        observation["age_s"] = age

        return observation

    @app.get("/health")
    def health():

        observation = store.get()
        error = store.get_error()

        age = (
            max(
                0.0,
                time.time()
                - observation["timestamp"]
            )
            if observation is not None
            else None
        )

        ready = (
            observation is not None
            and error is None
            and age <= max_age_s
        )

        return {
            "status": (
                "ok" if ready
                else "unavailable"
            ),
            "service": "clanka_perception",
            "mode": mode,
            "observation_available": (
                observation is not None
            ),
            "observation_age_s": age,
            "error": error
        }

    @app.get("/scene")
    def scene():
        return get_fresh_scene()

    @app.get("/objects")
    def objects():

        observation = get_fresh_scene()

        return observation["objects"]

    @app.get("/objects/{label}")
    def object_by_label(label: str):

        observation = get_fresh_scene()

        candidates = [
            obj
            for obj in observation["objects"]
            if obj["label"] == label
            and obj.get("visible", True)
        ]

        if not candidates:
            raise HTTPException(
                status_code=404,
                detail=f"Object not found: {label}"
            )

        return max(
            candidates,
            key=lambda obj: obj["confidence"]
        )

    return app