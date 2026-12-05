"""Edit a simulated scene and run the existing planner and motion compiler."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from motion.kinematics import BaxterKinematics, MotionIKError
from motion.rerun_export import export_rerun
from motion.trajectory import compile_trajectory
from motion.voxels import object_size_m
from reasoning.__main__ import MODES, plan_request
from reasoning.planner import RELATION_FIELDS, validate_scene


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
    """Manage a session's scene, robot pose, and Rerun recordings."""

    def __init__(self, scene, *, arm: str, output_dir: Path, connect_url: str | None):
        self.output_dir = output_dir
        self.connect_url = connect_url
        self.operations = Lock()
        self.model = BaxterKinematics(arm)
        self.state = {"revision": -1}
        self._arm_state = None
        self._publish(_normalize_scene(scene), {"kind": "scene", "status": "success", "message": "Scene ready."})

    def _compile(self, actions, scene):
        start = self._arm_state or {"positions_rad": None, "gripper_open": 1.0}
        return compile_trajectory(
            actions, scene, self.model,
            initial_positions_rad=start["positions_rad"], initial_gripper_open=start["gripper_open"],
        )

    def _publish(self, scene, event, *, trajectory=None, initial_scene=None):
        if trajectory is None:
            trajectory = self._compile([], scene)
        revision = self.state["revision"] + 1
        name = f"{revision:06d}"
        metadata = {**event, "revision": revision}
        with TemporaryDirectory(prefix=".pending-", dir=self.output_dir) as temp:
            staging = Path(temp)
            (staging / "trajectory.json").write_text(json.dumps(trajectory, allow_nan=False), encoding="utf-8")
            export_rerun(
                trajectory, scene if initial_scene is None else initial_scene, self.model,
                staging / "trajectory.rrd", staging / "trajectory.rbl", self.connect_url,
                controller=metadata,
            )
            staging.rename(self.output_dir / name)
        self._arm_state = trajectory["samples"][-1][self.model.arm]
        self.state = {
            "revision": revision,
            "scene": scene,
            "models": _models(),
            "rerun": {
                "live": self.connect_url is not None,
                "recording": f"/recordings/{name}/trajectory.rrd",
                "blueprint": f"/recordings/{name}/trajectory.rbl",
            },
            "last_event": {key: event[key] for key in ("kind", "status", "message")},
        }
        return self.state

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
        event = {"kind": "run", "command": command, "mode": mode}
        try:
            plan = plan_request(scene, command, mode)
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
        event["message"] = f"Simulated {len(plan['actions'])} actions. Replay ready in Rerun."
        return self._publish(updated, event, trajectory=trajectory, initial_scene=scene)
