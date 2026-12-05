"""Edit a simulated scene and run the existing planner and motion compiler."""

import json
import logging
import os
import shutil
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock, RLock, Thread
from time import monotonic
from uuid import uuid4

from motion.kinematics import BaxterKinematics, MotionIKError
from motion.keyframes import manipulation_profiles
from motion.passive import PRIMITIVES
from motion.rerun_export import ControllerRecording
from motion.tabletop import TOP_Z, X_LIMITS, Y_LIMITS, place_on_table, shuffled_poses
from motion.trajectory import compile_trajectory
from motion.voxels import object_size_m
from reasoning.__main__ import HERE as REASONING_DIR, MODES, plan_request
from reasoning.planner import RELATION_FIELDS, validate_scene

from . import BLUEPRINT_NAME, RECORDING_NAME
from .demo_udp import DemoUDPClient
from .hardware import HardwareClient, JOINT_SPEED, PERIOD
from tools.digital_twin.core import MAX_JOINT_SPEED_RAD_S
from .simulator import SimulationProcess


LOG = logging.getLogger(__name__)


@dataclass
class _Playback:
    trajectory: dict
    scene: dict
    final_scene: dict
    event: dict
    start_event: dict
    run_id: str
    start_time_s: float | None = None
    cursor: int = 0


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
        self.recording_access = RLock()
        self.model = BaxterKinematics(arm)
        self._telemetry_model = BaxterKinematics(arm)
        self.state = {"revision": -1}
        self._arms_state = None
        self._pending = None
        self._calibration = calibration
        self._demo_arm_udp = demo_arm_udp
        self._hardware = None
        self._source = "simulated"
        self._simulated_scene = scene
        self._camera = None
        if demo_arm_udp:
            self._hardware = DemoUDPClient(hardware_port)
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
            self._publish(scene, {"kind": "scene", "status": "success", "message": "Scene ready."})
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
        if self._camera is not None:
            self._camera.close()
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

    def _compile(self, actions, scene, *, background=False, measured=None):
        initial = {}
        if measured is not None:
            initial["initial_positions_rad"] = {side: [measured[name] for name in names]
                                                for side, names in self.model.joint_names_by_arm.items()}
        elif self._arms_state is not None:
            initial = {
                "initial_positions_rad": {arm: sample["positions_rad"] for arm, sample in self._arms_state.items()},
                "initial_gripper_open": {arm: sample["gripper_open"] for arm, sample in self._arms_state.items()},
            }
        if background:
            simulator = self._simulator
            if simulator is None:
                raise RuntimeError("The simulator stopped before the motion could be compiled.")
            options = {}
            if self._hardware is not None:
                options.update(sample_hz=1 / PERIOD, cruise=True, auto_pickup_arm=self._demo_arm_udp,
                               joint_speed_limit_rad_s=MAX_JOINT_SPEED_RAD_S if self._demo_arm_udp else JOINT_SPEED)
            return simulator.compile(actions, scene, **initial, **options)
        return compile_trajectory(actions, scene, self.model, **initial)

    @contextmanager
    def _stage_trajectory(self, trajectory, revision, scene=None, run_id=None):
        with TemporaryDirectory(prefix=".pending-", dir=self.output_dir) as temp:
            staging = Path(temp)
            (staging / "trajectory.json").write_text(json.dumps(trajectory, allow_nan=False), encoding="utf-8")
            if scene is not None:
                snapshot = {"run_id": run_id, "source": self._source, "scene": scene}
                (staging / "scene.json").write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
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
                    recording.show_camera(self._source == "camera")
                    if self._camera is not None:
                        self._camera.reset_display()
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
        if self._preview and self._preview.start_event["revision"] != revision:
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
            "animation_available": self._simulator is not None,
            "backend_running": True,
            "backend_restartable": self._backend_restartable,
            "backend_pid": os.getpid(),
            "simulation_running": self._simulator is not None,
            "simulation_pid": self._simulator.pid if self._simulator is not None else None,
            "scene": scene,
            "scene_source": self._source,
            "preview_id": preview.run_id if preview else None,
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
            "last_event": {key: event[key] for key in ("kind", "status", "message")},
        }
        if self._hardware is not None:
            self.state["hardware"] = {
                "mode": "demo_arm_udp" if self._demo_arm_udp else "calibrated",
                "arm": self.model.arm,
                "running": self._hardware_worker is not None,
                "preview": None if preview is None else {
                    "id": preview.run_id,
                    "command": preview.event["command"],
                    "mode": preview.event["mode"],
                    "actions": [action["action"] for action in preview.event["plan"]["actions"]],
                    "arms": sorted({frame["active_arm"] for frame in preview.trajectory["samples"]
                                    if frame["action_index"] >= 0}),
                    "duration_s": preview.trajectory["samples"][-1]["time_s"],
                },
            }
        return self.state

    def _queue(self, trajectory, scene, final_scene, event, *, run_id=None):
        revision = self.state["revision"] + 1
        start_event = {**event, "revision": revision, "status": "running",
                       "message": "Playing the saved run in Rerun." if run_id else "Simulating motion."}
        with self.recording_access:
            self._check_open()
            if self._simulator is None:
                raise RuntimeError("The simulator stopped before the motion could start.")
            run_id = run_id or uuid4().hex
            with self._stage_trajectory(trajectory, revision, scene, run_id):
                playback = _Playback(trajectory, scene, final_scene, event, start_event, run_id)
                self._simulator.play(trajectory["samples"])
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
        batch = [{**sample, "time_s": job.start_time_s + sample["time_s"]}
                 for sample in samples[start:end]]
        # A sink may accept part of the batch before it reports an error.
        self._last_time_s = batch[-1]["time_s"]
        self._recording.write_samples(batch, self._telemetry_model)
        job.cursor = end
        if end < len(samples):
            return

        self._last_time_s += 1e-6
        self._recording.note(self._last_time_s, job.event["message"], idle=True)
        self._recording.flush()
        self._preview = job
        if self._hardware is None:
            self._arms_state = {arm: batch[-1][arm] for arm in self.model.joint_names_by_arm}
        self._pending = None
        self._set_state(job.start_event["revision"], job.final_scene, job.event)

    def _tick(self, event):
        kind, now, *sample_range = event
        job = self._pending
        try:
            if job is not None and kind == "samples":
                self._advance(job, now, *sample_range)
            elif (job is None and kind == "idle" and not self._write_hardware_feedback()
                  and self._hardware_worker is None):
                self._last_time_s = self._timeline_time(now)
                self._recording.write_idle(self._last_time_s, self._telemetry_model)
        except Exception as exc:
            LOG.exception("Simulation telemetry failed")
            if self._hardware_worker is not None:
                self._hardware_cancel.set()
            if job is not None:
                self._pending = None
                failed = {
                    **job.event, "status": "error", "message": f"Could not stream the simulated motion: {exc}",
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
                    if self._camera is not None:
                        self._camera.write_latest(self._recording, self._timeline_time(monotonic()))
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

    def view_state(self):
        with self.recording_access:
            state, camera = self.state, self._camera
        if camera is None:
            return state
        try:
            live = camera.scene()
        except ValueError as exc:
            return {**state, "camera_scene": {"frame_id": "base", "objects": []}, "camera_status": str(exc)}
        return {**state, "camera_scene": live}

    def select_source(self, payload):
        source = payload.get("source")
        if source not in ("simulated", "camera"):
            raise ValueError("Choose a supported scene source.")
        if source == self._source:
            return self.state
        camera = None
        scene = self._simulated_scene
        if source == "camera":
            from .camera import ControllerCamera

            self._simulated_scene = self.state["scene"]
            scene = {"frame_id": "base", "objects": []}
            camera = ControllerCamera()
        previous = self._camera
        message = ("Showing live camera detections. Simulate captures their poses."
                   if camera else "Simulated objects selected.")
        try:
            with self.recording_access:
                old_source = self._source
                try:
                    self._recording.show_camera(camera is not None, self._timeline_time(monotonic()))
                    self._camera, self._source = camera, source
                    state = self._publish(scene, {"kind": "scene", "status": "success", "message": message})
                except Exception:
                    self._camera, self._source = previous, old_source
                    self._recording.show_camera(previous is not None, self._timeline_time(monotonic()))
                    raise
        except Exception:
            if camera is not None:
                camera.close()
            raise
        if previous is not None:
            previous.close()
        return state

    def align_simulation(self, _payload):
        if self._hardware is None:
            raise ValueError("Select a Baxter playback mode to read the arm pose.")
        measured = self._hardware.joint_snapshot()["positions"]
        self._arms_state = {side: {"positions_rad": [measured[n] for n in names], "gripper_open": 1.}
                            for side, names in self.model.joint_names_by_arm.items()}
        return self._publish(self.state["scene"], {"kind": "scene", "status": "success",
                             "message": "Copied measured arm positions into the simulator."})

    def edit(self, payload):
        if self._source == "camera":
            raise ValueError("Select Simulated objects to edit poses.")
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
            reference = json.loads((REASONING_DIR / "demo_scene.json").read_text(encoding="utf-8"))
            poses = shuffled_poses(scene, reference_scene=reference)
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

    def _plan(self, payload, scene, *, animation_only=False):
        mode, command = payload.get("mode"), payload.get("command")
        if mode not in MODES:
            raise ValueError("Choose Offline, JEV, or ChatGPT.")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Enter a command.")
        command = command.strip()
        event = {"kind": "animation" if animation_only else "run", "command": command, "mode": mode,
                 "decision": {"backend": mode}}
        try:
            plan = plan_request(scene, command, mode, decision_log=event["decision"],
                                respect_manipulation_arm=self._hardware is not None,
                                tabletop_geometry=self._calibration is None)
        except ValueError as exc:
            return {**event, "status": "no_plan", "message": str(exc)}
        except RuntimeError as exc:
            return {**event, "status": "error", "message": str(exc)}
        event.update(plan=plan, status=plan["status"], message=plan["message"])
        return event

    def run(self, payload):
        return self.animate(payload)

    def _command_scene(self):
        if self._camera is None:
            return self.state["scene"]
        snapshot = self._camera.scene()
        return {**_normalize_scene(snapshot), "observation_time_s": snapshot["observation_time_s"]}

    def animate(self, payload):
        try:
            scene = self._command_scene()
        except ValueError as exc:
            return self._publish({"frame_id": "base", "objects": []},
                                 {"kind": "animation", "status": "error", "message": str(exc)})
        event = self._plan(payload, scene, animation_only=True)
        if event["status"] != "success":
            return self._publish(scene, event)
        plan = event["plan"]
        try:
            trajectory = self._compile(plan, scene, background=True)
        except (ValueError, MotionIKError, RuntimeError) as exc:
            return self._publish(scene, {**event, "status": "error", "message": str(exc)})
        updated = _normalize_scene({**scene, "objects": plan["final_scene"]["objects"]})
        event["capture_episodes"] = {frame["action_index"]: frame["episode_id"]
                                     for frame in trajectory["keyframes"] if frame.get("episode_id")}
        event["message"] = f"Simulated {len(plan['actions'])} actions."
        if self._hardware is not None or self._source == "camera":
            updated = scene
            event["message"] += " Starting object poses retained."
        return self._queue(trajectory, scene, updated, event)

    def hardware_preview(self, payload):
        run = self._preview
        if run is None or payload.get("preview_id") != run.run_id:
            raise ValueError("Simulate the command first, then select its saved preview.")
        return self._queue(run.trajectory, run.scene, run.final_scene, run.event, run_id=run.run_id)

    def hardware_execute(self, payload):
        with self.recording_access:
            self._check_open()
            if self._hardware is None or payload.get("confirmed") is not True:
                raise ValueError("Use Execute on Baxter in a hardware-enabled controller.")
            run = None
            preview_id = payload.get("preview_id")
            if preview_id is not None:
                run = self._preview
                if run is None or run.run_id != preview_id:
                    raise ValueError("The selected run changed. Refresh the controller.")
                if any(k in payload and payload[k] != run.event[k] for k in ("command", "mode")):
                    raise ValueError("The selected run belongs to a different command or model.")
                scene, command = run.scene, run.event
            else:
                if not isinstance(payload.get("command"), str) or not payload["command"].strip():
                    raise ValueError("Enter a command to execute on Baxter.")
                if payload.get("mode") not in MODES:
                    raise ValueError("Select a decision model.")
                scene = self._command_scene()
                command = {"command": payload["command"].strip(), "mode": payload["mode"]}

            self._preview = None
            self._hardware_cancel.clear()
            revision = self.state["revision"] + 1
            event = {**command, "kind": "hardware", "status": "running",
                     "message": "Preparing synchronized simulation and Baxter playback.",
                     "preview_id": preview_id or uuid4().hex}
            worker = Thread(target=self._execute_hardware, args=(run, revision, scene, event),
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
        readings = []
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
            self._last_time_s = self._timeline_time(received)
            # One accepted target clocks both the simulated frame and the physical telemetry.
            samples.append({**planned, "time_s": self._last_time_s})
            readings.append({
                "time_s": self._last_time_s, "active_arm": arm,
                "hardware": {"positions_rad": measured, "target_rad": [target[name] for name in names[arm]],
                             "feedback_age_s": state["feedback_age"]},
            })
            self._arms_state = {
                side: {**planned[side], "positions_rad": measured[side], "gripper_open": openings[side]}
                for side in names
            }
        if samples:
            self._recording.write_samples(samples, self._telemetry_model)
            self._recording.write_hardware_readings(readings)
        return bool(samples)

    def _execute_hardware(self, run, revision, scene, event):
        try:
            if run is None:
                measured = self._hardware.feedback()["positions"]
                planned = self._plan(event, scene)
                if planned["status"] != "success":
                    raise ValueError(planned["message"])
                if self._hardware_cancel.is_set():
                    raise RuntimeError("Hardware run cancelled.")
                event.update(plan=planned["plan"], decision=planned["decision"])
                trajectory = self._compile(event["plan"], scene, background=True, measured=measured)
                with self._stage_trajectory(trajectory, revision, scene, event["preview_id"]):
                    self._check_open()
            else:
                trajectory = run.trajectory
            if self._hardware_cancel.is_set():
                raise RuntimeError("Hardware run cancelled.")
            program = self._hardware.from_saved_run(trajectory, self._hardware_cancel)
            event = {**event, "message": "Playing the simulation and Baxter together."}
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
                if self._source == "simulated":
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
