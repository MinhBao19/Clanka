"""Poll perception in the background and log into an existing Rerun recording."""

import logging
from threading import Event, Lock, Thread
from time import monotonic, time

import numpy as np
import requests
import rerun as rr

from perception.src.clanka_perception.scene_adapter import BASE_FRAMES, metric_objects, require_live_scene


DEFAULT_SCENE_URL = "http://127.0.0.1:8003/scene"
COLORS = {"soda_can": [70, 130, 240], "can": [70, 130, 240], "cup": [245, 240, 185]}
LOG = logging.getLogger(__name__)
STATUS_PATH = "metadata/perception"


class PerceptionPoller:
    """Keep only the latest HTTP response. Consumers never wait for the camera."""

    def __init__(self, url, *, image_url=None):
        self.url = url
        self.image_url = image_url
        self.image = (None, None, None)
        self.lock = Lock()
        self.stopping = Event()
        self.thread = Thread(target=self._poll, name="perception-poll", daemon=True)
        self.latest = None, "Waiting for workspace perception"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopping.set()
        self.thread.join(timeout=1.5)

    def snapshot(self):
        with self.lock:
            return self.latest

    def _poll(self):
        with requests.Session() as session:
            session.trust_env = False
            while not self.stopping.is_set():
                try:
                    response = session.get(self.url, timeout=(0.35, 0.55))
                    response.raise_for_status()
                    scene = response.json()
                    require_live_scene(scene, time())
                    snapshot = scene, None
                except (requests.RequestException, ValueError) as exc:
                    snapshot = None, f"Workspace perception unavailable ({exc})"
                with self.lock:
                    self.latest = snapshot
                if self.image_url:
                    try:
                        response = session.get(self.image_url, timeout=(0.35, 0.55))
                        response.raise_for_status()
                        if response.headers.get("Content-Type", "").split(";")[0] != "image/jpeg":
                            raise ValueError("Expected an annotated JPEG frame")
                        stamp = float(response.headers.get("X-Frame-Timestamp", time()))
                        image = stamp, response.content, None
                    except (requests.RequestException, ValueError) as exc:
                        image = None, None, f"Camera image unavailable ({exc}). Enable perception --preview."
                    with self.lock:
                        self.image = image
                self.stopping.wait(0.15)


class PerceptionOverlay:
    """Smooth independent tracks, tolerate missed frames, and clear expired entities."""

    def __init__(self, *, transform=None, preview=False, timeout=1.0, alpha=0.55):
        self.transform = transform
        self.preview = preview
        self.timeout = timeout
        self.alpha = alpha
        self.tracks = {}
        self.timestamp = float("-inf")
        self.status = None

    def _clear(self, log, path):
        log(path, rr.Clear(recursive=True), strict=True)
        del self.tracks[path]

    def update(self, log, snapshot, *, now=None, clock=None):
        now = time() if now is None else now
        clock = monotonic() if clock is None else clock
        scene, error = snapshot
        if scene is not None:
            try:
                require_live_scene(scene, now)
            except ValueError as exc:
                scene, error = None, str(exc)
        root = None
        matrix = None
        if scene is not None:
            frame = scene.get("coordinate_frame")
            if isinstance(frame, str) and frame in BASE_FRAMES:
                root = "world/perception"
            elif frame == "camera_optical" and self.transform is not None:
                root, matrix = "world/perception", self.transform
            elif frame == "camera_optical" and self.preview:
                root = "world/camera_preview"
                matrix = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
            else:
                error = scene.get("calibration_error") or "Waiting for Baxter-base calibration"

        if root and scene["timestamp"] > self.timestamp:
            self.timestamp = scene["timestamp"]
            for object_id, label, center, size in metric_objects(scene, now):
                position = np.array(center, dtype=float)
                if matrix is not None:
                    if position[2] <= 0:
                        continue
                    position = matrix[:3, :3] @ position + matrix[:3, 3]
                if not np.isfinite(position).all() or np.max(np.abs(position)) > 10:
                    continue
                path = f"{root}/{object_id}"
                previous, seen = self.tracks.get(path, (position, clock))
                if clock - seen < self.timeout:
                    position = previous + self.alpha * (position - previous)
                age = max(0.0, now - scene["timestamp"])
                self.tracks[path] = position, clock - age
                caption = object_id + (" (camera preview)" if root.endswith("camera_preview") else "")
                log(path, rr.Boxes3D(centers=[position], sizes=[size], colors=[COLORS.get(label, [80, 200, 150])],
                                     labels=[caption]), strict=True)

        for path, (_, seen) in tuple(self.tracks.items()):
            if not root or not path.startswith(root + "/") or clock - seen >= self.timeout:
                self._clear(log, path)

        status = error or ("Camera-relative preview" if root == "world/camera_preview"
                           else "Live workspace perception (visualisation only)")
        if status != self.status:
            log(STATUS_PATH, rr.TextDocument(status), strict=True)
            LOG.info("%s", status)
            self.status = status

    def close(self, log):
        for path in tuple(self.tracks):
            self._clear(log, path)
