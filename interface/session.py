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
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic

from motion.kinematics import BaxterKinematics, MotionIKError
from motion.keyframes import manipulation_profiles
from motion.passive import PRIMITIVES
from motion.rerun_export import ControllerRecording
from motion.tabletop import TOP_Z, X_LIMITS, Y_LIMITS, place_on_table, shuffled_poses
from motion.trajectory import compile_trajectory
from motion.voxels import object_size_m
from reasoning.__main__ import MODES, plan_request
from reasoning.planner import RELATION_FIELDS, validate_scene

from . import BLUEPRINT_NAME, RECORDING_NAME
from .demo_udp import DemoUDPClient
from .hardware import HardwareClient, Program, prepare
from .simulator import SimulationProcess
from .validation import check_preconditions, check_trajectory, terminal_scene


LOG = logging.getLogger(__name__)


@dataclass
class _Playback:
    trajectory: dict
    scene: dict
    final_scene: dict
    event: dict
    start_event: dict
    hardware: Program | None = None
    start_time_s: float | None = None
    cursor: int = 0

    @property
    def speed(self):
        return 4 if self.hardware else 2


@dataclass(frozen=True)
class _HardwarePreview:
    identifier: str
    revision: int
    expires: float
    program: Program
    event: dict


def _normalize_scene(scene):
    normalized = validate_scene(scene)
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

    def __init__(self, scene, *, arm: str, output_dir: Path, connect_url: str | None,
                 calibration=None, hardware_port=8766, backend_restartable=True, demo_arm_udp=False):
        if demo_arm_udp and calibration is not None:
            raise ValueError("Choose either demo arm playback or calibrated hardware manipulation.")
        scene = _normalize_scene(calibration.scene(scene) if calibration else scene)
        self.output_dir = output_dir
        self.connect_url = connect_url
        self._backend_restartable = backend_restartable
        self.operations = Lock()
        self.recording_access = Lock()
        self.model = BaxterKinematics(arm)
        self._telemetry_model = BaxterKinematics(arm)
        self.state = {"revision": -1}
        self._arms_state = None
        self._pending = None
        self._calibration = calibration
        self._demo_arm_udp = demo_arm_udp
        self._hardware = None
        startup_message = "Scene ready."
        if demo_arm_udp:
            self._hardware = DemoUDPClient(hardware_port)
            try:
                measured = self._hardware.feedback()["positions"]
            except (RuntimeError, OSError) as exc:
                startup_message = f"Scene ready. Baxter feedback unavailable. {exc}"
            else:
                self._arms_state = {side: {"positions_rad": [measured[n] for n in names], "gripper_open": 1.0}
                                    for side, names in self.model.joint_names_by_arm.items()}
                startup_message = "Scene ready. Demo arms aligned to Baxter feedback."
        elif calibration:
            self._hardware = HardwareClient(arm, self.model.joint_names_by_arm, hardware_port, calibration=calibration)
        self._preview = None
        self._hardware_cancel = Event()
        self._hardware_worker = None
        self._hardware_feedback = Queue(maxsize=256)
        self._clock_origin = monotonic()
        self._last_time_s = -1.0
        self._stopping = Event()
        self._worker = Thread(target=self._stream, name="clanka-simulation", daemon=True)
        self._recording_id = 1
        self._recording = self._open_recording(self._recording_id)
        self._simulator = None
        try:
            self._simulator = SimulationProcess(arm)
            self._publish(scene, {"kind": "scene", "status": "success", "message": startup_message})
            self._worker.start()
        except BaseException:
            if self._simulator is not None:
                self._simulator.close()
            self._recording.close()
            raise

    def close(self):
        self._stopping.set()
        self._hardware_cancel.set()
        with self.recording_access:
            simulator, self._simulator = self._simulator, None
            hardware_worker = self._hardware_worker
        if simulator is not None:
            simulator.close()
        if hardware_worker is not None:
            hardware_worker.join()
        self._worker.join()
        with self.recording_access:
            self._recording.close()

    def _recording_dir(self, recording_id):
        return self.output_dir / "recordings" / str(recording_id)

    def _open_recording(self, recording_id):
        directory = self._recording_dir(recording_id)
        return ControllerRecording(directory / RECORDING_NAME, directory / BLUEPRINT_NAME, self.connect_url,
                                   show_table=self._calibration is None, show_hardware=self._hardware is not None)

    def recording_file(self, name, recording_id=None):
        recording_id = self._recording_id if recording_id is None else recording_id
        if not 1 <= recording_id <= self._recording_id:
            raise FileNotFoundError("Recording not found.")
        return self._recording_dir(recording_id) / name

    @contextmanager
    def recording_snapshot(self, recording_id=None):
        with ExitStack() as files:
            with self.recording_access:
                self._check_open()
                path = self.recording_file(RECORDING_NAME, recording_id)
                if recording_id is None or recording_id == self._recording_id:
                    self._recording.flush()
                source = files.enter_context(path.open("rb"))
                size = os.fstat(source.fileno()).st_size
            yield source, size

    def _compile(self, actions, scene, *, background=False):
        initial = {}
        if self._arms_state is not None:
            initial = {
                "initial_positions_rad": {arm: sample["positions_rad"] for arm, sample in self._arms_state.items()},
                "initial_gripper_open": {arm: sample["gripper_open"] for arm, sample in self._arms_state.items()},
            }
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
        return max(now - self._clock_origin, self._last_time_s + 1e-6)

    def _check_open(self):
        if self._stopping.is_set():
            raise RuntimeError("The backend is shutting down.")

    def _record_snapshot(self, recording, trajectory, scene, event, revision, time_s):
        recording.begin(
            trajectory, scene, self._telemetry_model,
            controller={**event, "revision": revision}, time_s=time_s,
        )
        sample = {**trajectory["samples"][0], "time_s": time_s}
        recording.write_samples([sample], self._telemetry_model)
        recording.flush()
        return {arm: sample[arm] for arm in self.model.joint_names_by_arm}

    def _publish(self, scene, event):
        trajectory = self._compile([], scene)
        trajectory["controller_event"] = {**event, "input_scene": scene}
        revision = self.state["revision"] + 1
        with self._stage_trajectory(trajectory, revision):
            with self.recording_access:
                self._check_open()
                time_s = self._timeline_time(monotonic()) if revision else 0.0
                self._last_time_s = time_s
                self._arms_state = self._record_snapshot(self._recording, trajectory, scene, event, revision, time_s)
        return self._set_state(revision, scene, event)

    def new_recording(self, _payload):
        scene = self.state["scene"]
        trajectory = self._compile([], scene)
        revision = self.state["revision"] + 1
        recording_id = self._recording_id + 1
        event = {"kind": "recording", "status": "success", "message": f"Recording {recording_id} started."}
        with self.recording_access:
            self._check_open()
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
        return state

    def _set_state(self, revision, scene, event, *, running=False):
        if self._preview and self._preview.revision != revision:
            self._preview = None
        preview = self._preview
        recordings = [
            {"id": number, "recording": f"/recordings/{number}/{RECORDING_NAME}",
             "blueprint": f"/recordings/{number}/{BLUEPRINT_NAME}"}
            for number in range(1, self._recording_id + 1)
        ]
        self.state = {
            "revision": revision,
            "running": running,
            "backend_running": True,
            "backend_restartable": self._backend_restartable,
            "backend_pid": os.getpid(),
            "simulation_running": self._simulator is not None,
            "simulation_pid": self._simulator.pid if self._simulator is not None else None,
            "scene": scene,
            "tabletop": None if self._calibration else {
                "frame_id": "base", "height_m": TOP_Z, "x_limits_m": X_LIMITS, "y_limits_m": Y_LIMITS,
            },
            "models": _models(),
            "primitives": [
                *({"id": name, "arm": arm, "description": description}
                  for name, (arm, description) in PRIMITIVES.items()),
                *({"id": name, "arms": ["left", "right"]} for name in manipulation_profiles()["actions"]),
            ],
            "composed_actions": [{"id": "move_relative", "arms": ["left", "right"],
                                  "description": "Move a simulated object by a scene-frame offset in metres."}],
            "rerun": {
                "live": self.connect_url is not None,
                "recording_id": self._recording_id,
                "recording": recordings[-1]["recording"],
                "blueprint": recordings[-1]["blueprint"],
                "recordings": recordings,
            },
            "last_event": {key: event[key] for key in ("kind", "status", "message", "run_id", "warning", "validation") if key in event},
        }
        if self._hardware is not None:
            self.state["hardware"] = {
                "mode": "demo_arm_udp" if self._demo_arm_udp else "calibrated",
                "arm": self.model.arm,
                "running": self._hardware_worker is not None,
                "preview": None if preview is None else {
                    "id": preview.identifier,
                    "command": preview.event["command"],
                    "actions": [action["action"] for action in preview.event["plan"]["actions"]],
                    "arms": sorted({frame["active_arm"] for frame in preview.program.trajectory["samples"]
                                    if frame["action_index"] >= 0}),
                    "duration_s": preview.program.trajectory["samples"][-1]["time_s"],
                },
            }
        return self.state

    def _queue(self, trajectory, scene, final_scene, event, *, hardware=None):
        revision = self.state["revision"] + 1
        start_event = {**event, "revision": revision, "status": "running",
                       "message": "Previewing the hardware path in Rerun." if hardware else "Simulating motion."}
        trajectory["controller_event"] = {**start_event, "input_scene": scene}
        with self.recording_access:
            self._check_open()
            if self._simulator is None:
                raise RuntimeError("The simulator stopped before the motion could start.")
            with self._stage_trajectory(trajectory, revision):
                playback = _Playback(trajectory, scene, final_scene, event, start_event, hardware)
                self._simulator.play([{"time_s": sample["time_s"] / playback.speed}
                                      for sample in trajectory["samples"]])
            self._pending = playback
            state = self._set_state(revision, scene, start_event, running=True)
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
        batch = [{**sample, "time_s": job.start_time_s + sample["time_s"] / job.speed}
                 for sample in samples[start:end]]
        # A sink may accept part of the batch before it reports an error.
        self._last_time_s = batch[-1]["time_s"]
        self._recording.write_samples(batch, self._telemetry_model)
        job.cursor = end
        if end < len(samples):
            return

        self._last_time_s += 1e-6
        final_scene = job.final_scene
        if "validation" in job.event:
            observed, _ = terminal_scene(job.event["plan"], job.scene, samples[job.cursor - 1])
            if not self._hardware:
                final_scene = observed
            validation = {**job.event["validation"], "playback_completed": True, "consumed_samples": job.cursor}
            job.event["validation"] = validation
            path = self.output_dir / f"{job.start_event['revision']:06d}" / "validation.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(validation, indent=2, allow_nan=False))
            temporary.replace(path)
        self._recording.note(self._last_time_s, job.event["message"], idle=True)
        self._recording.flush()
        if job.hardware:
            self._preview = _HardwarePreview(uuid4().hex, job.start_event["revision"], monotonic() + 180,
                                             job.hardware, job.event)
        else:
            self._arms_state = {arm: batch[-1][arm] for arm in self.model.joint_names_by_arm}
        self._pending = None
        self._set_state(job.start_event["revision"], _normalize_scene(final_scene), job.event)

    def _tick(self, event):
        kind, now, *sample_range = event
        job = self._pending
        try:
            if job is not None and kind == "samples":
                self._advance(job, now, *sample_range)
            elif job is None and kind == "idle" and not self._write_hardware_feedback():
                self._last_time_s = self._timeline_time(now)
                self._recording.write_idle(self._last_time_s, self._telemetry_model)
        except Exception:
            LOG.exception("Simulation telemetry failed")
            if self._hardware_worker is not None:
                self._hardware_cancel.set()
            if job is not None:
                self._pending = None
                failed = {
                    **job.event, "status": "error", "message": "Could not stream the simulated motion.",
                }
                self._set_state(job.start_event["revision"], job.scene, failed)
                try:
                    self._last_time_s = self._timeline_time(monotonic())
                    self._recording.note(self._last_time_s, failed["message"], idle=True)
                except Exception:
                    LOG.exception("Could not log the failed simulation")

    def _stream(self):
        while not self._stopping.is_set():
            with self.recording_access:
                simulator = self._simulator
            if simulator is None:
                return
            try:
                event = simulator.read(timeout=0.25)
            except (EOFError, OSError, ValueError):
                event = None
            with self.recording_access:
                if self._stopping.is_set():
                    return
                if event is not None:
                    self._tick(event)
                    continue
                if simulator.alive:
                    continue
                self._simulator = None
                self._pending = None
                self._preview = None
                self._hardware_cancel.set()
                event = {"kind": "backend", "status": "error", "message": "Simulator exited. Restart the backend."}
                self._set_state(self.state["revision"], self.state["scene"], event,
                                running=self._hardware_worker is not None)
            simulator.close()

    def edit(self, payload):
        operation = payload.get("operation")
        scene = self.state["scene"]
        objects = [obj.copy() for obj in scene["objects"]]
        object_id = None
        on_table = payload.get("place_on_table", False)
        if type(on_table) is not bool or (on_table and operation not in ("add", "move")):
            raise ValueError("Use place_on_table with an add or move operation.")
        if self._calibration and (on_table or operation == "shuffle"):
            raise ValueError("Enter measured object poses for the calibrated tabletop.")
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

    def _plan(self, payload, scene):
        mode, command = payload.get("mode"), payload.get("command")
        if mode not in MODES:
            raise ValueError("Choose Offline, JEV, or ChatGPT.")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Enter a command.")
        command = command.strip()
        event = {"kind": "run", "run_id": uuid4().hex, "timestamp": datetime.now(timezone.utc).isoformat(),
                 "command": command, "mode": mode, "decision": {"backend": mode}}
        try:
            plan = plan_request(scene, command, mode, decision_log=event["decision"],
                                respect_manipulation_arm=self._demo_arm_udp)
        except RuntimeError as exc:
            return {**event, "status": "error", "message": str(exc), "warning": {"code": "planner_error", "message": str(exc)}}
        event.update(plan=plan, status=plan["status"], message=plan["message"])
        if plan["status"] != "success":
            event["warning"] = {"code": plan["status"], "message": plan["message"]}
        elif not plan["actions"]:
            message = "This command is already satisfied in the current scene; there is no action to perform."
            event.update(status="already_satisfied", message=message, warning={"code": "already_satisfied", "message": message})
        return event

    def run(self, payload):
        scene = self.state["scene"]
        if self._demo_arm_udp:
            return self.hardware_preview(payload)
        event = self._plan(payload, scene)
        if event["status"] != "success":
            return self._publish(scene, event)
        plan = event["plan"]
        try:
            check_preconditions(plan, scene)
            trajectory = self._compile(plan, scene, background=True)
            event["validation"] = check_trajectory(plan, scene, trajectory, self.model)
            updated, _ = terminal_scene(plan, scene, trajectory["samples"][-1])
        except (ValueError, RuntimeError) as exc:
            return self._publish(scene, {**event, "status": "error", "message": str(exc),
                "warning": {"code": "motion_not_executable", "message": str(exc)}})
        trajectory["validation"] = event["validation"]
        updated = _normalize_scene(updated)
        event["capture_episodes"] = {frame["action_index"]: frame["episode_id"]
                                     for frame in trajectory["keyframes"] if frame.get("episode_id")}
        event["message"] = f"Simulated {len(plan['actions'])} actions."
        if self._calibration:
            updated = scene
            event["message"] += " Measured scene poses were kept."
        return self._queue(trajectory, scene, updated, event)

    def hardware_preview(self, payload):
        if self._hardware is None or self._simulator is None:
            raise ValueError("Enable hardware playback and start the simulator to preview Baxter motion.")
        scene = self.state["scene"]
        with self.recording_access:
            self._preview = None
            self.state = {**self.state, "hardware": {**self.state["hardware"], "preview": None}}
        event = self._plan(payload, scene)
        if event["status"] != "success":
            return self._publish(scene, event)
        snapshot = self._hardware.preview_feedback()
        if self._demo_arm_udp:
            program = self._simulator.prepare_demo(event["plan"], scene, snapshot)
        else:
            program = prepare(event["plan"], scene, self.model, self._calibration, snapshot)
        event.update(kind="hardware_preview", message="Preview ready in Rerun. Hardware readiness is checked at execution.")
        return self._queue(program.trajectory, scene, scene, event, hardware=program)

    def hardware_execute(self, payload):
        with self.recording_access:
            self._check_open()
            preview = self._preview
            if (preview is None or payload.get("preview_id") != preview.identifier
                    or payload.get("confirmed") is not True or monotonic() >= preview.expires):
                raise ValueError("Review and confirm a current hardware preview before moving Baxter.")
            event = {**preview.event, "message": "Driving physical Baxter.", "preview_id": preview.identifier}
            return self._start_hardware(self.state["scene"], event, program=preview.program)

    def _start_hardware(self, scene, event, *, program=None, payload=None):
        self._check_open()
        self._preview = None
        self._hardware_cancel.clear()
        revision = self.state["revision"] + 1
        event = {**event, "kind": "hardware", "status": "running"}
        worker = Thread(target=self._execute_hardware, args=(program, revision, scene, event, payload),
                        name="clanka-hardware", daemon=True)
        self._hardware_worker = worker
        state = self._set_state(revision, scene, event, running=True)
        worker.start()
        return state

    def hardware_stop(self, _payload):
        self._hardware_cancel.set()
        return self.state

    def _queue_hardware_feedback(self, program, index, target, state):
        try:
            self._hardware_feedback.put_nowait((monotonic(), program.trajectory["samples"][index], target, state))
        except Full as exc:
            raise RuntimeError("Baxter telemetry is backed up. Hardware run stopped.") from exc

    def _write_hardware_feedback(self):
        samples = []
        names = self._telemetry_model.joint_names_by_arm
        while True:
            try:
                received, planned, target, state = self._hardware_feedback.get_nowait()
            except Empty:
                break
            arm = planned["active_arm"]
            measured = {side: [state["positions"][name] for name in names[side]] for side in names}
            if self._demo_arm_udp:
                openings = {side: planned[side]["gripper_open"] for side in names}
            else:
                openings = {side: (state["grippers"].get(side) or {}).get("opening", planned[side]["gripper_open"])
                            for side in names}
            tool_pose = self._telemetry_model.links(measured["left"], measured["right"], openings)[f"{arm}_gripper_tcp"]
            self._last_time_s = self._timeline_time(received)
            samples.append({
                **planned, "time_s": self._last_time_s,
                "tool_target": planned["tool_pose"],
                "tool_pose": tool_pose.tolist(),
                "hardware": {"positions_rad": measured, "target_rad": [target[name] for name in names[arm]],
                             "feedback_age_s": state["feedback_age"], "gripper_open": openings},
            })
            self._arms_state = {
                side: {**planned[side], "positions_rad": measured[side], "gripper_open": openings[side]}
                for side in names
            }
        if samples:
            self._recording.write_samples(samples, self._telemetry_model)
        return bool(samples)

    def _execute_hardware(self, program, revision, scene, event, payload):
        try:
            if payload is not None:
                planned = self._plan(payload, scene)
                if planned["status"] != "success":
                    raise ValueError(planned["message"])
                simulator = self._simulator
                if simulator is None or self._hardware_cancel.is_set():
                    raise RuntimeError("Hardware run cancelled.")
                program = simulator.prepare_demo(planned["plan"], scene, self._hardware.feedback())
                event = {**planned, **event, "message": "Driving physical Baxter."}
                with self._stage_trajectory(program.trajectory, revision):
                    if self._hardware_cancel.is_set():
                        raise RuntimeError("Hardware run cancelled.")
            with self.recording_access:
                self._check_open()
                if self._hardware_cancel.is_set():
                    raise RuntimeError("Hardware run cancelled.")
                self._set_state(revision, scene, event, running=True)
                self._last_time_s = self._timeline_time(monotonic())
                self._recording.begin(
                    program.trajectory, scene, self._telemetry_model,
                    controller={**event, "revision": revision}, time_s=self._last_time_s,
                )
                preview_start = {**program.trajectory["samples"][0], "time_s": self._last_time_s}
                self._recording.write_samples([preview_start], self._telemetry_model)
            self._hardware.execute(
                program, self._hardware_cancel,
                on_feedback=lambda index, target, state: self._queue_hardware_feedback(program, index, target, state),
            )
        except (RuntimeError, ValueError, OSError) as error:
            event = {**event, "status": "error", "message": str(error)}
        except Exception:
            LOG.exception("Hardware execution failed")
            event = {**event, "status": "error", "message": "Hardware execution failed. Check the controller log."}
        else:
            if self._demo_arm_udp:
                scene = _normalize_scene({**scene, "objects": event["plan"]["final_scene"]["objects"]})
                message = "Baxter completed the demo arm motion. The simulator applied the object actions."
            else:
                message = "Baxter reached the targets. Verify object poses before the next command."
            event = {**event, "status": "success", "message": message}
        with self.recording_access:
            self._hardware_worker = None
            if not self._stopping.is_set():
                try:
                    self._write_hardware_feedback()
                except (OSError, RuntimeError, ValueError):
                    LOG.exception("Could not log final Baxter feedback to Rerun")
                self._set_state(revision, scene, event)
                self._last_time_s = self._timeline_time(monotonic())
                try:
                    self._recording.note(self._last_time_s, event["message"], idle=True)
                except (OSError, RuntimeError):
                    LOG.exception("Could not log hardware result to Rerun")
