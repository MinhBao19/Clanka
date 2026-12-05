"""Capture one calibrated planner scene and display independent live camera frames."""

from contextlib import ExitStack
import logging
import os
from time import time

from perception.src.clanka_perception.scene_adapter import require_live_scene, to_reasoning_scene
from tools.digital_twin.perception_overlay import DEFAULT_SCENE_URL, PerceptionOverlay, PerceptionPoller


LOG = logging.getLogger(__name__)


class ControllerCamera:
    def __init__(self):
        url = os.environ.get("CLANKA_PERCEPTION_URL") or DEFAULT_SCENE_URL
        self.resources = ExitStack()
        self.reset_display()
        self.poller = self.resources.enter_context(PerceptionPoller(url, image_url=url.rsplit("/", 1)[0] + "/preview.jpg"))

    def close(self):
        self.resources.close()

    def reset_display(self):
        self.overlay = PerceptionOverlay()
        self.image_key = None
        self.write_error = None

    def scene(self):
        observation, error = self.poller.snapshot()
        if error:
            raise ValueError(error)
        now = time()
        require_live_scene(observation, now)
        scene = to_reasoning_scene(observation, now=now)
        if not scene["objects"]:
            raise ValueError("No visible objects with calibrated metric positions in the current camera frame.")
        return {**scene, "observation_time_s": observation["timestamp"]}

    def write_latest(self, recording, time_s):
        snapshot = self.poller.snapshot()
        with self.poller.lock:
            stamp, jpeg, error = self.poller.image
        key = stamp, error
        try:
            recording.write_camera(time_s, self.overlay, snapshot, jpeg, error, key != self.image_key)
            self.image_key = key
            self.write_error = None
        except Exception as exc:
            # A camera display failure must not stop the simulation or hardware feedback.
            if self.write_error != str(exc):
                LOG.exception("Could not display the live perception feed")
                self.write_error = str(exc)
