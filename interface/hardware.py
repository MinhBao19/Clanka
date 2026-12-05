"""Compile a calibrated tabletop preview and drive it over the Baxter agent lease."""

import json
from copy import deepcopy
from dataclasses import dataclass
from http.client import HTTPException
from math import isfinite
from threading import Event
from time import monotonic
from urllib.error import HTTPError

import numpy as np

from motion.kinematics import BaxterKinematics
from motion.trajectory import _transform, compile_trajectory
from motion.voxels import object_size_m
from tools.digital_twin.http_util import call, token


JOINT_SPEED = 0.12
PERIOD = 0.05
MAX_DURATION = 180
MAX_AGE = 0.2
TRACKING_TOLERANCE = 0.08
SETTLE_TOLERANCE = 0.02


@dataclass(frozen=True)
class Calibration:
    frame_id: str
    base_from_frame: np.ndarray
    tcp_bounds: np.ndarray

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Provide a Baxter calibration object.")
        frame = data.get("frame_id")
        if not isinstance(frame, str) or not frame.strip() or frame == "base":
            raise ValueError("Give the measured tabletop its own frame_id.")
        if "base_from_frame" in data:
            base = _transform(data["base_from_frame"], "base_from_frame")
            if base[2, 2] <= 0:
                raise ValueError("The calibrated tabletop Z axis must point up.")
        else:
            keys = ("origin_in_base_m", "x_point_in_base_m", "y_point_in_base_m")
            points = np.asarray([data.get(key) for key in keys], dtype=float)
            if points.shape != (3, 3) or not np.isfinite(points).all():
                raise ValueError("Provide the measured tabletop origin, +X point and +Y point in Baxter base.")
            origin, x_point, y_point = points
            x = x_point - origin
            y = y_point - origin
            z = np.cross(x, y)
            if np.linalg.norm(x) <= 1e-6 or np.linalg.norm(z) <= 1e-8 or z[2] <= 0:
                raise ValueError("The measured tabletop points must define an upright, non-collinear frame.")
            x /= np.linalg.norm(x)
            z /= np.linalg.norm(z)
            base = np.eye(4)
            base[:3, :3] = np.column_stack((x, np.cross(z, x), z))
            base[:3, 3] = origin
        bounds = np.asarray(data.get("tcp_bounds_m"), dtype=float)
        if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] >= bounds[:, 1]) or bounds[2, 0] < 0):
            raise ValueError("Provide increasing X, Y and Z TCP bounds above the measured tabletop.")
        return cls(frame, base, bounds)

    def scene(self, scene):
        if scene.get("frame_id") != self.frame_id:
            raise ValueError("The scene frame must match the measured tabletop calibration.")
        return {**scene, "base_from_frame": self.base_from_frame.tolist()}

    def check_path(self, poses):
        base = self.base_from_frame
        points = (np.asarray(poses)[:, :3, 3] - base[:3, 3]) @ base[:3, :3]
        if (not np.isfinite(points).all() or np.any(points < self.tcp_bounds[:, 0])
                or np.any(points > self.tcp_bounds[:, 1])):
            raise ValueError("The motion leaves the configured physical TCP workspace.")


@dataclass(frozen=True)
class Program:
    trajectory: dict
    start: dict
    targets: list[dict]
    gripper_steps: dict[int, int]


def _distance(first, second):
    return max(abs(first[name] - value) for name, value in second.items())


def _hardware_plan(plan, scene):
    """Use a lift and release for physical relative moves instead of a recorded approach."""
    objects = {obj["object_id"]: obj for obj in scene["objects"]}
    poses = {object_id: obj["transform"] for object_id, obj in objects.items()}
    destinations = {}
    actions = []
    indices = []
    for action in plan["actions"]:
        indices.append(len(actions))
        kind, object_id = action["action"], action.get("object_id")
        if kind == "move_relative":
            target = np.array(poses[object_id], dtype=float)
            target[:3, 3] += action["offset_m"]
            size, _ = object_size_m(objects[object_id])
            bottom = target[2, 3] - np.abs(target[2, :3]) @ (np.asarray(size) / 2)
            if bottom < -1e-6:
                raise ValueError(f"The relative move would place {object_id} below the calibrated tabletop.")
            target = target.tolist()
            common = {key: action[key] for key in ("arm", "object_id") if key in action}
            actions.extend([
                {**common, "action": "pick_up"},
                {**common, "action": "move_to", "target_transform": target},
                {**common, "action": "release", "target_transform": target},
            ])
            poses[object_id] = target
        else:
            actions.append(action)
            if kind in {"move_to", "tilt_wrist", "return_upright"}:
                destinations[object_id] = action.get("target_transform", poses.get(action.get("target_id")))
            elif kind == "release":
                target = action.get("target_transform", destinations.pop(object_id, None))
                if target is not None:
                    poses[object_id] = target
    result = {**plan, "actions": actions}
    if "command_segments" in plan:
        result["command_segments"] = [{**segment, "action_index": indices[segment["action_index"]]}
                                      for segment in plan["command_segments"]]
    return result


def prepare(plan, scene, model, calibration, snapshot):
    """Freeze the exact joint path and gripper events for operator review."""
    measured = snapshot["positions"]
    checked_model = BaxterKinematics(model.arm)
    measured_by_side = {side: [measured[name] for name in names]
                        for side, names in model.joint_names_by_arm.items()}

    def check_configuration(q, opening):
        angles = {**measured_by_side, model.arm: q}
        calibration.check_path([checked_model.forward(q)])
        contact = checked_model.self_contact(angles["left"], angles["right"],
                                             {"left": 1., "right": 1., model.arm: opening})
        if contact:
            raise ValueError(f"Modeled Baxter collision between {contact[0]} and {contact[1]}.")

    def check_segment(start, end, grip, end_grip):
        steps = max(2, int(np.ceil(np.max(np.abs(end - start)) / 0.025)))
        try:
            for t in np.linspace(0., 1., steps + 1):
                check_configuration(start + (end - start) * t, grip + (end_grip - grip) * t)
        except ValueError:
            return False
        return True

    check_configuration(measured_by_side[model.arm], 1.)
    trajectory = compile_trajectory(
        _hardware_plan(plan, scene), calibration.scene(scene), model, sample_hz=1 / PERIOD,
        joint_speed_limit_rad_s=JOINT_SPEED, initial_positions_rad=measured_by_side, initial_gripper_open=1.,
        check_segment=check_segment,
    )
    samples = trajectory["samples"]
    if len(samples) < 2:
        raise ValueError("There are no hardware actions to execute.")
    if samples[-1]["time_s"] > MAX_DURATION:
        raise ValueError("The hardware plan exceeds the maximum run duration.")
    if trajectory["final_held_object_id"] is not None:
        raise ValueError("Finish the hardware plan by releasing the object.")
    calibration.check_path([sample["tool_pose"] for sample in samples])
    targets = []
    for sample in samples:
        target = dict(zip(model.joint_names, sample[model.arm]["positions_rad"]))
        for name, value in target.items():
            low, high = snapshot["limits"][name]
            if not low <= value <= high:
                raise ValueError(f"The path exceeds Baxter's measured URDF limit for {name}.")
        targets.append(target)
        for side, names in model.joint_names_by_arm.items():
            if side != model.arm:
                sample[side]["positions_rad"] = [measured[name] for name in names]
        contact = checked_model.self_contact(
            sample["left"]["positions_rad"], sample["right"]["positions_rad"],
            {side: sample[side]["gripper_open"] for side in model.joint_names_by_arm},
        )
        if contact:
            raise ValueError(f"The preview has a modeled Baxter collision between {contact[0]} and {contact[1]}.")
    gripper_steps = {}
    opening = 1.
    for knot in trajectory["keyframes"]:
        index = knot["sample_index"]
        end = samples[index][model.arm]["gripper_open"]
        if end != opening:
            if end not in (0, 1):
                raise ValueError("Hardware requires discrete gripper open and close keyframes.")
            gripper_steps[index] = int(end)
            opening = end
    return Program(trajectory, snapshot, targets, gripper_steps)


class AgentClient:
    def __init__(self, names, port):
        self.names = set(names)
        self.agent = f"http://127.0.0.1:{port}"
        self.secret = token()

    def _request(self, path, payload=None):
        try:
            result = call(self.agent, path, self.secret, payload, timeout=0.09)
        except HTTPError as error:
            with error:
                try:
                    detail = json.load(error)["error"]
                except (ValueError, KeyError, TypeError, OSError, HTTPException):
                    detail = str(error)
            raise RuntimeError(f"Baxter rejected {path}. {detail}") from error
        except (OSError, ValueError, HTTPException) as error:
            raise RuntimeError(f"Baxter agent unavailable. {error}") from error
        if not isinstance(result, dict):
            raise RuntimeError("Invalid response from Baxter agent.")
        return result

    def _read_snapshot(self):
        started = monotonic()
        state = self._request("/state")
        return state, monotonic() - started

    def _check_joint_feedback(self, state, transit):
        age = state.get("feedback_age")
        if type(age) not in (int, float) or not isfinite(age) or age < 0:
            if rejected := state.get("last_joint_rejection"):
                raise RuntimeError(f"Baxter agent rejected the joint sample. {rejected}")
            raise RuntimeError("Baxter agent has no valid joint feedback timestamp.")
        if age + transit >= MAX_AGE:
            raise RuntimeError(f"Baxter joint feedback is stale. Sample age {age:.3f} s, round trip {transit:.3f} s.")
        if (not isinstance(state.get("instance"), str) or type(state.get("sequence")) is not int
                or state["sequence"] <= 0):
            raise RuntimeError("Baxter agent did not report a valid feedback sequence.")
        measured = state.get("positions")
        if (not isinstance(measured, dict) or measured.keys() != self.names
                or any(type(value) not in (int, float) or not isfinite(value) for value in measured.values())):
            raise RuntimeError("Complete measured Baxter joint angles are required.")

    def _check_joint_limits(self, state):
        limits = state.get("limits")
        if (not isinstance(limits, dict) or limits.keys() != self.names
                or any(not isinstance(pair, list) or len(pair) != 2
                       or not all(type(v) in (int, float) and isfinite(v) for v in pair)
                       or not pair[0] < pair[1] for pair in limits.values())):
            raise RuntimeError("Baxter must report its URDF joint limits.")

    def preview_feedback(self):
        """Read the measured start pose for a simulation-only preview."""
        state, transit = self._read_snapshot()
        self._check_joint_feedback(state, transit)
        self._check_joint_limits(state)
        return state

    def feedback(self, *, session=None):
        """Verify physical drive readiness before arming and during execution."""
        state, transit = self._read_snapshot()
        if state.get("allow_motion") is not True:
            raise RuntimeError("The Baxter agent has motion disabled. Check whether it was started with --follow-only.")
        if state.get("ready") is not True:
            issues = state.get("readiness_issues", [])
            detail = "; ".join(str(issue) for issue in issues) if isinstance(issues, list) else ""
            if rejected := state.get("last_joint_rejection"):
                detail = f"{detail}. Last rejected joint sample: {rejected}" if detail else str(rejected)
            raise RuntimeError(f"Baxter is inhibited. {detail}" if detail else "Baxter assembly or cuff feedback is not ready.")
        self._check_joint_feedback(state, transit)
        if state.get("session") != session or (session and state.get("fault")):
            raise RuntimeError(state.get("fault") or "Another Baxter drive session is active or the lease expired.")
        if session is None:
            self._check_joint_limits(state)
        return state


class HardwareClient(AgentClient):
    def __init__(self, arm, names_by_arm, port, *, calibration=None):
        super().__init__(set(names_by_arm["left"]) | set(names_by_arm["right"]), port)
        self.arm = arm
        self.calibration = calibration
        self.model = BaxterKinematics(arm) if calibration else None

    def feedback(self, *, session=None):
        state = super().feedback(session=session)
        grippers = state.get("grippers")
        grip = grippers.get(self.arm) if isinstance(grippers, dict) else None
        if not isinstance(grip, dict) or grip.get("usable") is not True:
            if isinstance(grippers, dict) and self.arm not in grippers:
                raise RuntimeError(f"The agent is not configured for the {self.arm} electric gripper.")
            issues = state.get("gripper_issues", {})
            detail = "; ".join(issues.get(self.arm, [])) if isinstance(issues, dict) else ""
            if detail:
                raise RuntimeError(f"Baxter {self.arm} gripper is inhibited. {detail}")
            raise RuntimeError("A calibrated electric gripper with fresh feedback is required.")
        opening = grip.get("opening")
        if type(opening) not in (int, float) or not 0 <= opening <= 1:
            raise RuntimeError("Baxter did not report a valid gripper position.")
        if session is None:
            self._check_joint_limits(state)
            if (grip.get("ready") is not True or grip.get("moving") is not False
                    or grip.get("released") is not True or opening < 0.95):
                raise RuntimeError("Start with the electric gripper fully open and stationary.")
        return state

    def execute(self, program: Program, cancel: Event, *, on_feedback=None):
        """Dispatch the reviewed targets and optionally report (index, target, state).

        The callback receives the snapshot checked before each accepted command.
        It runs in the drive loop and should return promptly.
        """
        if cancel.is_set():
            raise RuntimeError("Hardware run cancelled.")
        initial = program.start
        passive = {name: value for name, value in initial["positions"].items()
                   if not name.startswith(self.arm + "_")}
        current = self.feedback()
        if current["instance"] != initial["instance"] or _distance(current["positions"], initial["positions"]) > SETTLE_TOLERANCE:
            raise RuntimeError("Baxter moved or restarted after preview. Preview the command again.")
        if cancel.is_set():
            raise RuntimeError("Hardware run cancelled.")
        lease = self._request("/arm", {
            "arm": self.arm, "instance": initial["instance"], "positions": initial["positions"],
        }).get("session")
        if not isinstance(lease, str) or not lease:
            raise RuntimeError("Baxter did not return a drive lease.")
        sequence = current["sequence"]
        sequence_at = monotonic()
        deadline = sequence_at + MAX_DURATION + 30
        holding = False

        def tick(index, opening=None, *, check_grasp=True):
            nonlocal sequence, sequence_at
            target = program.targets[index]
            now = monotonic()
            if cancel.is_set() or now >= deadline:
                raise RuntimeError("Hardware run cancelled." if cancel.is_set() else "Hardware run timed out.")
            state = self.feedback(session=lease)
            if (state["instance"] != initial["instance"] or state["sequence"] < sequence
                    or (state["sequence"] == sequence and now - sequence_at >= MAX_AGE)):
                raise RuntimeError("Baxter joint feedback stopped updating.")
            if state["sequence"] > sequence:
                sequence, sequence_at = state["sequence"], now
            measured = state["positions"]
            if (_distance(measured, passive) > SETTLE_TOLERANCE
                    or _distance(measured, target) > TRACKING_TOLERANCE):
                raise RuntimeError("Baxter deviated from the reviewed joint path.")
            if self.model:
                self.calibration.check_path([self.model.forward([measured[name] for name in self.model.joint_names])])
            grip = state["grippers"][self.arm]
            if check_grasp and holding and grip.get("gripping") is not True:
                raise RuntimeError("Baxter lost its grip on the object.")
            if cancel.is_set():
                raise RuntimeError("Hardware run cancelled.")
            payload = {"session": lease, "positions": target}
            if opening is not None:
                payload["gripper_open"] = opening
            result = self._request("/command", payload)
            if result.get("accepted") is not True:
                raise RuntimeError("Baxter did not accept the motion update.")
            if on_feedback is not None:
                on_feedback(index, target.copy(), deepcopy(state))
            cancel.wait(max(0., PERIOD - (monotonic() - now)))
            return measured, grip, result

        def settle(index):
            expires = monotonic() + 2.
            while monotonic() < expires:
                measured, _, _ = tick(index)
                if _distance(measured, program.targets[index]) <= SETTLE_TOLERANCE:
                    return
            raise RuntimeError("Baxter did not reach the joint target.")

        try:
            for index in range(len(program.targets)):
                tick(index)
                if index in program.gripper_steps:
                    settle(index)
                    opening = program.gripper_steps[index]
                    _, _, response = tick(index, opening, check_grasp=False)
                    command = response.get("gripper_command")
                    if not isinstance(command, str) or not command:
                        raise RuntimeError("Baxter did not acknowledge the gripper request.")
                    expires = monotonic() + 4.
                    while monotonic() < expires:
                        _, grip, _ = tick(index, check_grasp=False)
                        reached = (grip.get("released") is True and grip.get("opening", -1) >= 0.95
                                   if opening else grip.get("gripping") is True)
                        if grip.get("command") == command and grip.get("moving") is False and reached:
                            holding = not opening
                            break
                    else:
                        raise RuntimeError("Baxter did not confirm the requested grasp or release.")
            settle(len(program.targets) - 1)
            if cancel.is_set():
                raise RuntimeError("Hardware run cancelled.")
        except BaseException:
            try:
                self._request("/stop", {"session": lease})
            except RuntimeError:
                # The independent ROS watchdog expires the lease on transport loss.
                pass
            raise
        else:
            self._request("/stop", {"session": lease})
