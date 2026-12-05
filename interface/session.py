"""Edit a simulated scene and run the existing planner and motion compiler."""

import json
import logging
import os
import shutil
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic

from motion.kinematics import BaxterKinematics, MotionIKError
from motion.rerun_export import ControllerRecording
from motion.trajectory import compile_trajectory
from motion.voxels import object_size_m
from reasoning.__main__ import MODES, plan_request
from reasoning.planner import RELATION_FIELDS, validate_scene


RECORDING_NAME = "controller.rrd"
BLUEPRINT_NAME = "controller.rbl"
PLAYBACK_INTERVAL = 0.1
IDLE_INTERVAL = 1.0
LOG = logging.getLogger(__name__)


@dataclass
class _Playback:
    trajectory: dict
    scene: dict
    final_scene: dict
    event: dict
    start_event: dict
    started_at: float | None = None
    start_time_s: float = 0.0
    cursor: int = 0


def _normalize_scene(scene):
    normalized = validate_scene(scene)
    if "base_from_frame" in scene:
        normalized["base_from_frame"] = scene["base_from_frame"]
    for obj in normalized["objects"]:
        obj["size_m"], obj["size_source"] = object_size_m(obj)
    return normalized


def _models():
    return [
        {"id": "offline", "label": "Offline", "available": True},
        {"id": "jev", "label": "JEV", "available": bool(os.getenv("TYPESAFE_API_KEY", "").strip())},
        {"id": "openai", "label": "ChatGPT", "available": bool(os.getenv("OPENAI_API_KEY", "").strip())},
    ]


class ControllerSession:
    """Manage the scene, robot pose, and one active Rerun recording."""

    def __init__(self, scene, *, arm: str, output_dir: Path, connect_url: str | None):
        self.output_dir = output_dir
        self.connect_url = connect_url
        self.operations = Lock()
        self.recording_access = Lock()
        self.model = BaxterKinematics(arm)
        self._telemetry_model = BaxterKinematics(arm)
        self.state = {"revision": -1}
        self._arm_state = None
        self._pending = None
        self._clock_origin = monotonic()
        self._last_time_s = -1.0
        self._stopping = Event()
        self._wake = Event()
        self._worker = Thread(target=self._stream, name="clanka-simulation", daemon=True)
        scene = _normalize_scene(scene)
        self._recording_id = 1
        self._recording = self._open_recording(self._recording_id)
        try:
            self._publish(scene, {"kind": "scene", "status": "success", "message": "Scene ready."})
            self._worker.start()
        except BaseException:
            self._recording.close()
            raise

    def close(self):
        with self.operations:
            self._stopping.set()
            self._wake.set()
            self._worker.join()
            with self.recording_access:
                self._recording.close()

    def _recording_dir(self, recording_id):
        return self.output_dir / "recordings" / str(recording_id)

    def _open_recording(self, recording_id):
        directory = self._recording_dir(recording_id)
        return ControllerRecording(directory / RECORDING_NAME, directory / BLUEPRINT_NAME, self.connect_url)

    def recording_file(self, name, recording_id=None):
        recording_id = self._recording_id if recording_id is None else recording_id
        if not 1 <= recording_id <= self._recording_id:
            raise FileNotFoundError("Recording not found.")
        return self._recording_dir(recording_id) / name

    @contextmanager
    def recording_snapshot(self, recording_id=None):
        with ExitStack() as files:
            with self.recording_access:
                path = self.recording_file(RECORDING_NAME, recording_id)
                if recording_id is None or recording_id == self._recording_id:
                    self._recording.flush()
                source = files.enter_context(path.open("rb"))
                size = os.fstat(source.fileno()).st_size
            yield source, size

    def _compile(self, actions, scene):
        start = self._arm_state or {"positions_rad": None, "gripper_open": 1.0}
        return compile_trajectory(
            actions, scene, self.model,
            initial_positions_rad=start["positions_rad"], initial_gripper_open=start["gripper_open"],
        )

    @contextmanager
    def _stage_trajectory(self, trajectory, revision):
        with TemporaryDirectory(prefix=".pending-", dir=self.output_dir) as temp:
            staging = Path(temp)
            (staging / "trajectory.json").write_text(json.dumps(trajectory, allow_nan=False), encoding="utf-8")
            yield
            staging.rename(self.output_dir / f"{revision:06d}")

    def _timeline_time(self, now):
        return max(now - self._clock_origin, self._last_time_s + 1e-6)

    def _record_snapshot(self, recording, trajectory, scene, event, revision, time_s):
        recording.begin(
            trajectory, scene, self._telemetry_model,
            controller={**event, "revision": revision}, time_s=time_s,
        )
        sample = {**trajectory["samples"][0], "time_s": time_s}
        recording.write_samples([sample], self._telemetry_model)
        recording.flush()
        return sample[self.model.arm]

    def _publish(self, scene, event):
        trajectory = self._compile([], scene)
        revision = self.state["revision"] + 1
        with self._stage_trajectory(trajectory, revision):
            with self.recording_access:
                time_s = self._timeline_time(monotonic()) if revision else 0.0
                self._last_time_s = time_s
                self._arm_state = self._record_snapshot(self._recording, trajectory, scene, event, revision, time_s)
        return self._set_state(revision, scene, event)

    def new_recording(self, _payload):
        scene = self.state["scene"]
        trajectory = self._compile([], scene)
        revision = self.state["revision"] + 1
        recording_id = self._recording_id + 1
        event = {"kind": "recording", "status": "success", "message": f"Recording {recording_id} started."}
        with self.recording_access:
            directory = self._recording_dir(recording_id)
            directory.mkdir()
            recording = None
            try:
                with self._stage_trajectory(trajectory, revision):
                    recording = self._open_recording(recording_id)
                    self._record_snapshot(recording, trajectory, scene, event, revision, time_s=0.)
            except BaseException:
                try:
                    if recording is not None:
                        recording.close()
                finally:
                    shutil.rmtree(directory)
                raise

            try:
                self._recording.close()
            except (OSError, RuntimeError):
                LOG.exception("Could not finalize recording %s", self._recording_id)
            self._recording = recording
            self._recording_id = recording_id
            self._clock_origin = monotonic()
            self._last_time_s = 0.
            state = self._set_state(revision, scene, event)
        self._wake.set()
        return state

    def _set_state(self, revision, scene, event, *, running=False):
        recordings = [
            {"id": number, "recording": f"/recordings/{number}/{RECORDING_NAME}",
             "blueprint": f"/recordings/{number}/{BLUEPRINT_NAME}"}
            for number in range(1, self._recording_id + 1)
        ]
        self.state = {
            "revision": revision,
            "running": running,
            "scene": scene,
            "models": _models(),
            "rerun": {
                "live": self.connect_url is not None,
                "recording_id": self._recording_id,
                "recording": recordings[-1]["recording"],
                "blueprint": recordings[-1]["blueprint"],
                "recordings": recordings,
            },
            "last_event": {key: event[key] for key in ("kind", "status", "message")},
        }
        return self.state

    def _queue(self, trajectory, scene, final_scene, event):
        revision = self.state["revision"] + 1
        start_event = {**event, "revision": revision, "status": "running", "message": "Simulating motion."}
        with self._stage_trajectory(trajectory, revision):
            playback = _Playback(trajectory, scene, final_scene, event, start_event)
        with self.recording_access:
            self._pending = playback
            state = self._set_state(revision, scene, start_event, running=True)
        self._wake.set()
        return state

    def _advance(self, job, now):
        if job.started_at is None:
            job.started_at = now
            job.start_time_s = self._timeline_time(now)
            self._last_time_s = job.start_time_s
            self._recording.begin(
                job.trajectory, job.scene, self._telemetry_model,
                controller=job.start_event, time_s=job.start_time_s,
            )

        elapsed = now - job.started_at
        samples = job.trajectory["samples"]
        end = job.cursor
        while end < len(samples) and samples[end]["time_s"] <= elapsed:
            end += 1
        if end == job.cursor:
            return

        batch = [{**sample, "time_s": job.start_time_s + sample["time_s"]} for sample in samples[job.cursor:end]]
        # A sink may accept part of the batch before it reports an error.
        # Reserve these timestamps so later writes cannot reuse them.
        self._last_time_s = batch[-1]["time_s"]
        self._recording.write_samples(batch, self._telemetry_model)
        self._recording.heartbeat(self._last_time_s)
        job.cursor = end
        if end < len(samples):
            self._recording.flush(timeout_sec=0)
            return

        self._last_time_s += 1e-6
        self._recording.note(self._last_time_s, job.event["message"], idle=True)
        self._recording.flush()
        self._arm_state = batch[-1][self.model.arm]
        self._pending = None
        self._set_state(job.start_event["revision"], job.final_scene, job.event)

    def _stream(self):
        while not self._stopping.is_set():
            with self.recording_access:
                now = monotonic()
                job = self._pending
                try:
                    if job is not None:
                        self._advance(job, now)
                    else:
                        self._last_time_s = self._timeline_time(now)
                        self._recording.heartbeat(self._last_time_s)
                        self._recording.flush(timeout_sec=0)
                except Exception:
                    LOG.exception("Simulation telemetry failed")
                    if job is not None:
                        self._pending = None
                        failed = {
                            **job.event, "status": "error", "message": "Could not stream the simulated motion.",
                        }
                        self._set_state(job.start_event["revision"], job.scene, failed)
                        try:
                            self._last_time_s = self._timeline_time(monotonic())
                            self._recording.note(self._last_time_s, failed["message"], idle=True)
                            self._recording.flush(timeout_sec=0)
                        except Exception:
                            LOG.exception("Could not log the failed simulation")
                interval = PLAYBACK_INTERVAL if self._pending is not None else IDLE_INTERVAL
            self._wake.wait(max(0., interval - (monotonic() - now)))
            self._wake.clear()

    def edit(self, payload):
        operation = payload.get("operation")
        scene = self.state["scene"]
        objects = [obj.copy() for obj in scene["objects"]]
        if operation == "add":
            item = payload.get("object")
            if not isinstance(item, dict):
                raise ValueError("An add operation needs an object with an ID, tag, and transform.")
            objects.append(item)
            object_id = item.get("object_id")
            message = f"Added {object_id}."
        elif operation in ("move", "delete"):
            object_id = payload.get("object_id")
            obj = next((obj for obj in objects if obj["object_id"] == object_id), None)
            if obj is None:
                raise ValueError("Choose an existing object.")
            if operation == "move":
                obj["transform"] = payload.get("transform")
                fields = ("inside_target_id", "on_target_id")
                for field in fields:
                    obj[field] = None
                message = f"Moved {object_id}."
            else:
                objects.remove(obj)
                fields = RELATION_FIELDS.values()
                message = f"Deleted {object_id}."
            for other in objects:
                for field in fields:
                    if other[field] == object_id:
                        other[field] = None
        else:
            raise ValueError("Choose add, move, or delete.")
        updated = _normalize_scene({**scene, "objects": objects})
        return self._publish(updated, {
            "kind": "edit", "status": "success", "message": message,
            "operation": operation, "object_id": object_id,
        })

    def run(self, payload):
        mode, command = payload.get("mode"), payload.get("command")
        if mode not in MODES:
            raise ValueError("Choose Offline, JEV, or ChatGPT.")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Enter a command.")
        command = command.strip()
        scene = self.state["scene"]
        event = {"kind": "run", "command": command, "mode": mode, "decision": {"backend": mode}}
        try:
            plan = plan_request(scene, command, mode, decision_log=event["decision"])
        except RuntimeError as exc:
            return self._publish(scene, {**event, "status": "error", "message": str(exc)})
        event.update(plan=plan, status=plan["status"], message=plan["message"])
        if plan["status"] != "success":
            return self._publish(scene, event)
        try:
            trajectory = self._compile(plan, scene)
        except MotionIKError as exc:
            return self._publish(scene, {**event, "status": "error", "message": str(exc)})
        updated = _normalize_scene({**scene, "objects": plan["final_scene"]["objects"]})
        event["message"] = f"Simulated {len(plan['actions'])} actions."
        return self._queue(trajectory, scene, updated, event)
