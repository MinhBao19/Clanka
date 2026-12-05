"""Edit a simulated scene and run the existing planner and motion compiler."""

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from uuid import uuid4
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic

from motion.kinematics import BaxterKinematics, MotionIKError
from motion.rerun_export import ControllerRecording
from motion.tabletop import TOP_Z, X_LIMITS, Y_LIMITS, place_on_table, shuffled_poses
from motion.trajectory import compile_trajectory
from motion.voxels import object_size_m
from reasoning.__main__ import MODES, plan_request
from reasoning.planner import RELATION_FIELDS, validate_scene

from .simulator import SimulationProcess
from .validation import check_preconditions, check_trajectory, terminal_scene


RECORDING_NAME = "controller.rrd"
BLUEPRINT_NAME = "controller.rbl"
LOG = logging.getLogger(__name__)


@dataclass
class _Playback:
    trajectory: dict
    scene: dict
    final_scene: dict
    event: dict
    start_event: dict
    start_time_s: float | None = None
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
        self._paused_at = None
        self._stopping = Event()
        self._wake = Event()
        self._worker = Thread(target=self._stream, name="clanka-simulation", daemon=True)
        scene = _normalize_scene(scene)
        self._recording_id = 1
        self._recording = self._open_recording(self._recording_id)
        self._simulator = None
        try:
            self._simulator = SimulationProcess(arm)
            self._publish(scene, {"kind": "scene", "status": "success", "message": "Scene ready."})
            self._worker.start()
        except BaseException:
            if self._simulator is not None:
                self._simulator.close()
            self._recording.close()
            raise

    def close(self):
        with self.operations:
            self._stopping.set()
            with self.recording_access:
                simulator, self._simulator = self._simulator, None
            self._wake.set()
            if simulator is not None:
                simulator.close()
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

    def _compile(self, actions, scene, *, background=False):
        start = self._arm_state or {"positions_rad": None, "gripper_open": 1.0}
        initial = {"initial_positions_rad": start["positions_rad"], "initial_gripper_open": start["gripper_open"]}
        if background:
            simulator = self._simulator
            if simulator is None:
                raise RuntimeError("The simulator stopped before the motion could be compiled.")
            return simulator.compile(actions, scene, **initial)
        return compile_trajectory(actions, scene, self.model, **initial)

    @contextmanager
    def _stage_trajectory(self, trajectory, revision):
        with TemporaryDirectory(prefix=".pending-", dir=self.output_dir) as temp:
            staging = Path(temp)
            (staging / "trajectory.json").write_text(json.dumps(trajectory, allow_nan=False), encoding="utf-8")
            if "validation" in trajectory:
                (staging / "validation.json").write_text(json.dumps(trajectory["validation"], indent=2, allow_nan=False))
            if "controller_event" in trajectory:
                (staging / "request.json").write_text(json.dumps(trajectory["controller_event"], indent=2, allow_nan=False))
            yield
            staging.rename(self.output_dir / f"{revision:06d}")

    def _timeline_time(self, now):
        elapsed = (now if self._paused_at is None else self._paused_at) - self._clock_origin
        return max(elapsed, self._last_time_s + 1e-6)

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
        trajectory["controller_event"] = {**event, "input_scene": scene}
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
            if self._paused_at is not None:
                self._paused_at = self._clock_origin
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
            "simulation_running": self._simulator is not None,
            "simulation_pid": self._simulator.pid if self._simulator is not None else None,
            "scene": scene,
            "tabletop": {"frame_id": "base", "height_m": TOP_Z, "x_limits_m": X_LIMITS, "y_limits_m": Y_LIMITS},
            "models": _models(),
            "rerun": {
                "live": self.connect_url is not None,
                "recording_id": self._recording_id,
                "recording": recordings[-1]["recording"],
                "blueprint": recordings[-1]["blueprint"],
                "recordings": recordings,
            },
            "last_event": {key: event[key] for key in ("kind", "status", "message", "run_id", "warning", "validation") if key in event},
        }
        return self.state

    def set_simulation(self, payload):
        running = payload.get("running")
        if type(running) is not bool:
            raise ValueError("Specify whether the simulator should be running.")
        if running == self.state["simulation_running"]:
            return self.state
        if running:
            simulator = SimulationProcess(self.model.arm)
            try:
                with self.recording_access:
                    if self._pending is not None:
                        simulator.play(self._pending.trajectory["samples"], self._pending.cursor)
                    self._clock_origin += monotonic() - self._paused_at
                    self._paused_at = None
                    self._simulator = simulator
                    self._simulation_status("Simulator started.")
            except BaseException:
                simulator.close()
                raise
        else:
            with self.recording_access:
                simulator, self._simulator = self._simulator, None
                self._paused_at = monotonic()
                self._simulation_status("Simulator stopped.")
            if simulator is not None:
                simulator.close()
        self._wake.set()
        return self.state

    def _simulation_status(self, message):
        self.state = {
            **self.state, "simulation_running": self._simulator is not None,
            "simulation_pid": self._simulator.pid if self._simulator is not None else None,
        }
        try:
            self._recording.note(self._last_time_s, message, hold_joints=self._simulator is None)
            self._recording.flush(timeout_sec=0)
        except (OSError, RuntimeError):
            LOG.exception("Could not log the simulator status")

    def _queue(self, trajectory, scene, final_scene, event):
        revision = self.state["revision"] + 1
        start_event = {**event, "revision": revision, "status": "running", "message": "Simulating motion."}
        trajectory["controller_event"] = {**start_event, "input_scene": scene}
        with self.recording_access:
            if self._simulator is None:
                raise RuntimeError("The simulator stopped before the motion could start.")
            with self._stage_trajectory(trajectory, revision):
                playback = _Playback(trajectory, scene, final_scene, event, start_event)
                self._simulator.play(trajectory["samples"], 0)
            self._pending = playback
            state = self._set_state(revision, scene, start_event, running=True)
        self._wake.set()
        return state

    def _advance(self, job, now, start, end):
        if job.start_time_s is None:
            job.start_time_s = self._timeline_time(now)
            self._last_time_s = job.start_time_s
            self._recording.begin(
                job.trajectory, job.scene, self._telemetry_model,
                controller=job.start_event, time_s=job.start_time_s,
            )

        samples = job.trajectory["samples"]
        if not start == job.cursor < end <= len(samples):
            raise RuntimeError("The simulator returned an invalid motion sample range.")
        batch = [{**sample, "time_s": job.start_time_s + sample["time_s"]} for sample in samples[start:end]]
        # A sink may accept part of the batch before it reports an error.
        self._last_time_s = batch[-1]["time_s"]
        self._recording.write_samples(batch, self._telemetry_model)
        self._recording.heartbeat(self._last_time_s, motion=True)
        job.cursor = end
        if end < len(samples):
            self._recording.flush(timeout_sec=0)
            return

        self._last_time_s += 1e-6
        # Compare the actually consumed terminal sample before committing completion.
        final_scene, _ = terminal_scene(job.event["plan"], job.scene, samples[job.cursor - 1])
        validation = {**job.event["validation"], "playback_completed": True, "consumed_samples": job.cursor}
        job.event["validation"] = validation
        path = self.output_dir / f"{job.start_event['revision']:06d}" / "validation.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(validation, indent=2, allow_nan=False))
        temporary.replace(path)
        self._recording.note(self._last_time_s, job.event["message"], idle=True)
        self._recording.flush()
        self._arm_state = batch[-1][self.model.arm]
        self._pending = None
        self._set_state(job.start_event["revision"], _normalize_scene(final_scene), job.event)

    def _tick(self, event):
        kind, now, *sample_range = event
        job = self._pending
        try:
            if job is not None and kind == "samples":
                self._advance(job, now, *sample_range)
            elif job is None and kind == "idle":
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

    def _stream(self):
        while not self._stopping.is_set():
            with self.recording_access:
                simulator = self._simulator
            if simulator is None:
                self._wake.wait()
                self._wake.clear()
                continue
            try:
                event = simulator.read(timeout=0.25)
            except (EOFError, OSError, ValueError):
                event = None
            with self.recording_access:
                if simulator is not self._simulator:
                    continue
                if event is not None:
                    self._tick(event)
                    continue
                if simulator.alive:
                    continue
                self._simulator = None
                self._paused_at = monotonic()
                self._simulation_status("Simulator process exited.")
            simulator.close()

    def edit(self, payload):
        operation = payload.get("operation")
        scene = self.state["scene"]
        objects = [obj.copy() for obj in scene["objects"]]
        object_id = None
        on_table = payload.get("place_on_table", False)
        if type(on_table) is not bool or (on_table and operation not in ("add", "move")):
            raise ValueError("Use place_on_table with an add or move operation.")
        if operation == "shuffle":
            poses = shuffled_poses(scene)
            for obj in objects:
                obj["transform"] = poses[obj["object_id"]]
                obj.update(dict.fromkeys(RELATION_FIELDS.values()))
            message = "Shuffled objects on the table."
        elif operation == "add":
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
            raise ValueError("Choose add, move, delete, or shuffle.")
        updated = _normalize_scene({**scene, "objects": objects})
        if on_table:
            obj = next(obj for obj in updated["objects"] if obj["object_id"] == object_id)
            obj["transform"] = place_on_table(updated, obj)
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
        event = {"kind": "run", "run_id": uuid4().hex, "timestamp": datetime.now(timezone.utc).isoformat(),
                 "command": command, "mode": mode, "decision": {"backend": mode}}
        def reject(message, code, status="error"):
            return self._publish(scene, {**event, "status": status, "message": message,
                                        "warning": {"code": code, "message": message}})
        try:
            plan = plan_request(scene, command, mode, decision_log=event["decision"])
        except RuntimeError as exc:
            return reject(str(exc), "planner_error")
        event.update(plan=plan, status=plan["status"], message=plan["message"])
        if plan["status"] != "success":
            return reject(plan["message"], plan["status"], plan["status"])
        if not plan["actions"]:
            return reject("This command is already satisfied in the current scene; there is no action to perform.",
                          "already_satisfied", "already_satisfied")
        try:
            check_preconditions(plan, scene)
            trajectory = self._compile(plan, scene, background=True)
            event["validation"] = check_trajectory(plan, scene, trajectory, self.model)
        except (ValueError, RuntimeError) as exc:
            return reject(str(exc), "motion_not_executable")
        trajectory["validation"] = event["validation"]
        updated, _ = terminal_scene(plan, scene, trajectory["samples"][-1])
        updated = _normalize_scene(updated)
        event["message"] = f"Simulated {len(plan['actions'])} actions."
        return self._queue(trajectory, scene, updated, event)
