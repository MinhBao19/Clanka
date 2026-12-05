"""Apply a reviewed arm-only tabletop trajectory through the Baxter UDP receiver."""

from copy import deepcopy
from itertools import count
import socket
from time import monotonic

from motion.kinematics import BaxterKinematics
from tools.digital_twin.core import JOINTS
from tools.digital_twin.joint_udp import COMMAND_PORT
from tools.digital_twin.send_sim_pose import check_segment, send_pose

from .hardware import (
    AgentClient, MAX_AGE, MAX_DURATION, PERIOD, SETTLE_TOLERANCE, TRACKING_TOLERANCE, _distance,
)


class DemoUDPClient(AgentClient):
    def __init__(self, port):
        super().__init__(JOINTS, port)
        self.address = ("127.0.0.1", COMMAND_PORT)
        self.model = None

    def execute(self, program, cancel, *, on_feedback=None):
        """Send full arm poses and report (sample index, target, measured state)."""
        if not program.targets or program.gripper_steps:
            raise ValueError("The UDP demo requires an arm-only trajectory.")
        if cancel.is_set():
            raise RuntimeError("Hardware run cancelled.")
        if self.model is None:
            self.model = BaxterKinematics("right")

        initial = program.start
        current = self.feedback()
        if (current["instance"] != initial["instance"]
                or _distance(current["positions"], initial["positions"]) > 0.01):
            raise RuntimeError("Baxter moved or restarted after preview. Preview the command again.")
        check_segment(self.model, current["positions"], program.targets[0], starting=True)
        if cancel.is_set():
            raise RuntimeError("Hardware run cancelled.")

        feedback_sequence = current["sequence"]
        feedback_at = monotonic()
        deadline = feedback_at + MAX_DURATION + 30
        command_sequences = count()

        def tick(index):
            nonlocal feedback_sequence, feedback_at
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
            distance = check_segment(self.model, measured, target, starting=index == 0)
            if distance > TRACKING_TOLERANCE:
                raise RuntimeError("Baxter deviated from the reviewed joint path.")
            if cancel.is_set():
                raise RuntimeError("Hardware run cancelled.")
            try:
                send_pose(sock, self.secret, lease, next(command_sequences), target)
            except (OSError, ValueError) as error:
                raise RuntimeError(f"Baxter UDP command failed. {error}") from error
            if on_feedback is not None:
                on_feedback(index, target.copy(), deepcopy(state))
            cancel.wait(max(0., PERIOD - (monotonic() - started)))
            return distance

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.09)
            sock.connect(self.address)
            lease = self._request("/arm", {"transport": "udp"}).get("session")
            if not isinstance(lease, str) or len(lease) != 32:
                raise RuntimeError("Baxter did not return a UDP drive lease.")
            try:
                for index in range(len(program.targets)):
                    distance = tick(index)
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
