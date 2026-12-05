"""Apply a reviewed arm-only tabletop trajectory through the Baxter UDP receiver."""

from copy import deepcopy
from itertools import count
import socket
from time import monotonic

from motion.tabletop import TOP_Z, X_LIMITS, Y_LIMITS
from tools.digital_twin.core import JOINTS
from tools.digital_twin.joint_udp import COMMAND_PORT
from tools.digital_twin.send_sim_pose import check_joint_distance, send_pose

from .hardware import (
    AgentClient, MAX_AGE, MAX_DURATION, PERIOD, SETTLE_TOLERANCE, TRACKING_TOLERANCE, Program, _distance, wait_for_sample,
)

START_TOLERANCE = 0.01


def _tracking_distance(measured, target, index):
    limit = START_TOLERANCE if index == 0 else TRACKING_TOLERANCE
    joint = max(target, key=lambda name: abs(target[name] - measured[name]))
    distance = abs(target[joint] - measured[joint])
    if distance > limit:
        raise RuntimeError(f"Sample {index}: {joint} measured {measured[joint]:.4f} rad, "
                           f"target {target[joint]:.4f} rad, difference {distance:.4f} rad "
                           f"(allowed {limit:g} rad).")
    return distance


class DemoUDPClient(AgentClient):
    def __init__(self, port):
        super().__init__(JOINTS, port)
        self.address = ("127.0.0.1", COMMAND_PORT)

    def from_saved_run(self, trajectory, cancel):
        start, targets = self._saved_targets(trajectory, cancel, START_TOLERANCE)
        for index, (target, sample) in enumerate(zip(targets, trajectory["samples"])):
            if cancel.is_set():
                raise RuntimeError("Hardware run cancelled.")
            if index:
                try:
                    check_joint_distance(targets[index - 1], target, starting=False)
                except ValueError as exc:
                    raise ValueError(f"Sample {index}: {exc}") from exc
            x, y, z = [row[3] for row in sample["tool_pose"][:3]]
            if X_LIMITS[0] < x < X_LIMITS[1] and Y_LIMITS[0] < y < Y_LIMITS[1] and z < TOP_Z:
                raise ValueError(f"Sample {index}: tool Z {z:.4f} m is below tabletop Z {TOP_Z:.4f} m "
                                 f"at X {x:.4f}, Y {y:.4f} in the Baxter base frame.")
        return Program(trajectory, start, targets, {})

    def execute(self, program, cancel, *, on_feedback=None):
        """Send full arm poses and report (sample index, target, measured state)."""
        if not program.targets or program.gripper_steps:
            raise ValueError("The UDP demo requires an arm-only trajectory.")
        if cancel.is_set():
            raise RuntimeError("Hardware run cancelled.")

        initial = program.start
        current = self.feedback()
        if (current["instance"] != initial["instance"]
                or _distance(current["positions"], initial["positions"]) > START_TOLERANCE):
            raise RuntimeError("Baxter moved or restarted after preview. Preview the command again.")
        _tracking_distance(current["positions"], program.targets[0], 0)
        if cancel.is_set():
            raise RuntimeError("Hardware run cancelled.")

        feedback_sequence = current["sequence"]
        feedback_at = monotonic()
        deadline = feedback_at + MAX_DURATION + 30
        command_sequences = count()

        def tick(index, *, scheduled=False):
            nonlocal feedback_sequence, feedback_at, origin
            started = monotonic()
            if cancel.is_set():
                raise RuntimeError("Hardware run cancelled.")
            if started >= deadline:
                raise RuntimeError("Hardware run timed out.")
            state = self.feedback(session=lease)
            sequence = state["sequence"]
            if (state["instance"] != initial["instance"] or sequence < feedback_sequence
                    or (sequence == feedback_sequence and started - feedback_at >= MAX_AGE)):
                raise RuntimeError("Baxter joint feedback stopped updating.")
            if sequence > feedback_sequence:
                feedback_sequence, feedback_at = sequence, started
            target = program.targets[index]
            measured = state["positions"]
            distance = _tracking_distance(measured, target, index)
            if cancel.is_set():
                raise RuntimeError("Hardware run cancelled.")
            if scheduled:
                if origin is None:
                    origin = monotonic()
                wait_for_sample(cancel, origin, samples, index)
                try:
                    send_pose(sock, self.secret, lease, next(command_sequences), target)
                except (OSError, ValueError) as error:
                    raise RuntimeError(f"Baxter UDP command failed. {error}") from error
            if on_feedback is not None:
                on_feedback(index, target.copy(), deepcopy(state))
            if not scheduled:
                cancel.wait(max(0., PERIOD - (monotonic() - started)))
            return distance

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.09)
            sock.connect(self.address)
            lease = self._request("/arm", {"transport": "udp"}).get("session")
            if not isinstance(lease, str) or len(lease) != 32:
                raise RuntimeError("Baxter did not return a UDP drive lease.")
            try:
                samples = program.trajectory["samples"]
                origin = None
                for index in range(len(program.targets)):
                    distance = tick(index, scheduled=True)
                expires = monotonic() + 2.
                while distance > SETTLE_TOLERANCE and monotonic() < expires:
                    distance = tick(index)
                if cancel.is_set():
                    raise RuntimeError("Hardware run cancelled.")
                if distance > SETTLE_TOLERANCE:
                    raise RuntimeError("Baxter did not reach the joint target.")
            except BaseException:
                try:
                    self._request("/stop", {"session": lease})
                except RuntimeError:
                    # The ROS watchdog also expires the lease on transport loss.
                    pass
                raise
            else:
                self._request("/stop", {"session": lease})
