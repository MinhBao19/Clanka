from __future__ import annotations

import json
import socket
import time

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from controller.controller_config import ControllerConfig


class PoseReceiver:
    """
    Receive validated controller-ready human pose packets over UDP.

    Responsibilities:

        UDP receive
        JSON decode
        packet schema validation
        sequence validation
        timestamp validation
        coordinate-system validation

    This class does NOT:

        select human arm geometry
        preprocess landmarks
        run optimisation
        publish commands
    """

    def __init__(self, config: ControllerConfig) -> None:
        self.controller_config = config
        self.config = config.network.pose_receiver
        self.runtime_config = config.runtime

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((self.config.bind_host, self.config.bind_port))
        self.socket.settimeout(self.config.socket_timeout_seconds)

        self.last_packet_wall_time: Optional[float] = None
        self.last_sequence_id: Optional[int] = None

        self.received_packets = 0
        self.accepted_packets = 0
        self.rejected_packets = 0
        self.out_of_order_packets = 0
        self.decode_errors = 0
        self.validation_errors = 0

        self.last_error: Optional[str] = None
        self.last_source_address: Optional[Tuple[str, int]] = None

        self._validate_config()

    # =================================================================
    # Public interface
    # =================================================================

    def receive(self) -> Optional[Dict[str, Any]]:
        """
        Receive one validated pose packet.

        Returns:
            packet
                Valid packet received.

            None
                Socket timeout or invalid packet.
        """

        try:
            payload, source_address = self.socket.recvfrom(
                self.config.maximum_packet_size_bytes
            )
        except socket.timeout:
            return None

        self.received_packets += 1
        self.last_source_address = source_address

        try:
            packet = self._decode_packet(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as error:
            self.decode_errors += 1
            self.rejected_packets += 1
            self.last_error = str(error)
            return None

        try:
            self._validate_packet(packet)
            self._validate_sequence(packet)
            self._validate_timestamp(packet)
        except (KeyError, TypeError, ValueError) as error:
            self.validation_errors += 1
            self.rejected_packets += 1
            self.last_error = str(error)
            return None

        sequence_id = int(packet["sequence_id"])

        self.last_packet_wall_time = time.monotonic()
        self.last_sequence_id = sequence_id
        self.accepted_packets += 1
        self.last_error = None

        return packet

    def receive_latest(self, on_packet=None) -> Optional[Dict[str, Any]]:
        """Return the newest validated UDP pose, discarding queued older poses.

        The controller cannot optimise every perception frame when OCRA is
        slower than the camera. Consuming the socket FIFO one packet per
        solve otherwise makes latency grow without bound.

        ``on_packet`` receives every validated, fresh packet drained from
        the socket, allowing experiment recording without treating each
        packet as a new optimisation request.
        """
        latest = self.receive()
        if latest is not None and on_packet is not None:
            on_packet(latest)

        # After the first normal receive, drain the queue without waiting.
        # Restore the original timeout even if decoding/recording fails.
        self.socket.setblocking(False)
        try:
            while True:
                try:
                    candidate = self.receive()
                except BlockingIOError:
                    break
                if candidate is not None:
                    latest = candidate
                    if on_packet is not None:
                        on_packet(candidate)
        finally:
            self.socket.settimeout(self.config.socket_timeout_seconds)
        return latest

    def receive_latest_nowait(self, on_packet=None) -> Optional[Dict[str, Any]]:
        """Nonblocking queue drain for the independent command-clock loop.

        Unlike receive_latest(), this never waits for the first UDP packet.
        """
        latest = None
        self.socket.setblocking(False)
        try:
            while True:
                try:
                    candidate = self.receive()
                except BlockingIOError:
                    break
                if candidate is not None:
                    latest = candidate
                    if on_packet is not None:
                        on_packet(candidate)
        finally:
            self.socket.settimeout(self.config.socket_timeout_seconds)
        return latest

    def close(self) -> None:
        self.socket.close()

    def reset_sequence_tracking(self) -> None:
        self.last_sequence_id = None

    def statistics(self) -> Dict[str, Any]:
        return {
            "received_packets": self.received_packets,
            "accepted_packets": self.accepted_packets,
            "rejected_packets": self.rejected_packets,
            "out_of_order_packets": self.out_of_order_packets,
            "decode_errors": self.decode_errors,
            "validation_errors": self.validation_errors,
            "last_error": self.last_error,
            "last_source_address": self.last_source_address,
            "last_sequence_id": self.last_sequence_id,
            "last_packet_wall_time": self.last_packet_wall_time,
        }

    # =================================================================
    # Packet validation
    # =================================================================

    def _validate_packet(self, packet: Mapping[str, Any]) -> None:
        if not isinstance(packet, Mapping):
            raise ValueError("Pose packet must be a JSON object.")

        if packet.get("message_type") != "upper_body_pose":
            raise ValueError(
                f"Unexpected pose message_type '{packet.get('message_type')}'."
            )

        required_fields = (
            "sequence_id",
            "timestamp",
            "coordinate_system",
            "landmarks",
            "arms",
        )

        for field in required_fields:
            if field not in packet:
                raise ValueError(
                    f"Pose packet is missing required field '{field}'."
                )

        sequence_id = packet["sequence_id"]

        if isinstance(sequence_id, bool):
            raise ValueError("sequence_id must be an integer.")

        try:
            sequence_id = int(sequence_id)
        except (TypeError, ValueError) as error:
            raise ValueError("sequence_id must be an integer.") from error

        if sequence_id < 0:
            raise ValueError("sequence_id must be non-negative.")

        timestamp = float(packet["timestamp"])

        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite.")

        landmarks = packet["landmarks"]

        if not isinstance(landmarks, Mapping):
            raise ValueError("landmarks must be a mapping.")

        arms = packet["arms"]

        if not isinstance(arms, Mapping):
            raise ValueError("arms must be a mapping.")

        coordinate_system = packet["coordinate_system"]

        if not isinstance(coordinate_system, Mapping):
            raise ValueError("coordinate_system must be a mapping.")

        self._validate_coordinate_system(coordinate_system)
        self._validate_landmarks(landmarks)
        self._validate_arms(arms)

        hands = packet.get("hands")

        if hands is not None:
            self._validate_hands(hands)

    # =================================================================
    # Sequence handling
    # =================================================================

    def _validate_sequence(self, packet: Mapping[str, Any]) -> None:
        if not self.runtime_config.reject_out_of_order_packets:
            return

        sequence_id = int(packet["sequence_id"])

        if self.last_sequence_id is None:
            return

        if sequence_id <= self.last_sequence_id:
            self.out_of_order_packets += 1

            raise ValueError(
                f"Pose sequence {sequence_id} is not newer than "
                f"{self.last_sequence_id}."
            )

    # =================================================================
    # Timestamp handling
    # =================================================================

    def _validate_timestamp(self, packet: Mapping[str, Any]) -> None:
        timestamp = float(packet["timestamp"])

        if timestamp < 0.0:
            raise ValueError("Pose timestamp must be non-negative.")

        current_wall_time = time.time()

        if timestamp > 1.0e8:
            age = current_wall_time - timestamp
            if age > self.runtime_config.maximum_pose_age_seconds:
                raise ValueError(
                    f"Pose timestamp is {age:.3f}s old, exceeding "
                    f"maximum_pose_age_seconds={self.runtime_config.maximum_pose_age_seconds:.3f}s."
                )
            future_offset = timestamp - current_wall_time

            if future_offset > self.runtime_config.maximum_future_timestamp_seconds:
                raise ValueError(
                    f"Pose timestamp is {future_offset:.3f}s in the future, "
                    f"exceeding configured maximum "
                    f"{self.runtime_config.maximum_future_timestamp_seconds:.3f}s."
                )

    # =================================================================
    # Coordinate system
    # =================================================================

    @staticmethod
    def _validate_coordinate_system(coordinate_system: Mapping[str, Any]) -> None:
        units = coordinate_system.get("units")

        if units is not None:
            units = str(units).strip().lower()

            if units not in {"metres", "meters", "m"}:
                raise ValueError(
                    f"Pose coordinate units must be metres, received '{units}'."
                )

        frame = coordinate_system.get(
            "frame",
            coordinate_system.get("name"),
        )

        if frame is not None and not str(frame).strip():
            raise ValueError("coordinate_system frame must not be empty.")

    # =================================================================
    # Landmark validation
    # =================================================================

    @staticmethod
    def _validate_landmarks(landmarks: Mapping[str, Any]) -> None:
        required_names = (
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
        )

        for name in required_names:
            if name not in landmarks:
                raise ValueError(
                    f"Pose packet is missing landmark '{name}'."
                )

            PoseReceiver._validate_landmark(
                landmarks[name],
                name,
            )

    @staticmethod
    def _validate_landmark(value: Any, name: str) -> None:
        if not isinstance(value, Mapping):
            raise ValueError(
                f"Landmark '{name}' must be a mapping."
            )

        required_fields = (
            "position",
            "confidence",
            "valid",
        )

        for field in required_fields:
            if field not in value:
                raise ValueError(
                    f"Landmark '{name}' is missing '{field}'."
                )

        valid = value["valid"]

        if not isinstance(valid, bool):
            raise ValueError(
                f"Landmark '{name}'.valid must be bool."
            )

        confidence = float(value["confidence"])

        if not np.isfinite(confidence):
            raise ValueError(
                f"Landmark '{name}'.confidence must be finite."
            )

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"Landmark '{name}'.confidence must be in [0, 1]."
            )

        position = value["position"]

        if position is None:
            if valid:
                raise ValueError(
                    f"Landmark '{name}' is valid but position is None."
                )

            return

        point = np.asarray(position, dtype=np.float64)

        if point.shape != (3,):
            raise ValueError(
                f"Landmark '{name}'.position must have shape (3,), "
                f"received {point.shape}."
            )

        if not np.all(np.isfinite(point)):
            raise ValueError(
                f"Landmark '{name}'.position contains non-finite values."
            )

        velocity = value.get("velocity")

        if velocity is not None:
            velocity_vector = np.asarray(
                velocity,
                dtype=np.float64,
            )

            if velocity_vector.shape != (3,):
                raise ValueError(
                    f"Landmark '{name}'.velocity must have shape (3,), "
                    f"received {velocity_vector.shape}."
                )

            if not np.all(np.isfinite(velocity_vector)):
                raise ValueError(
                    f"Landmark '{name}'.velocity contains non-finite values."
                )

    # =================================================================
    # Arm validation
    # =================================================================

    @staticmethod
    def _validate_arms(arms: Mapping[str, Any]) -> None:
        for side in ("left", "right"):
            if side not in arms:
                raise ValueError(
                    f"arms is missing '{side}'."
                )

            arm = arms[side]

            if not isinstance(arm, Mapping):
                raise ValueError(
                    f"arms.{side} must be a mapping."
                )

            if "valid" not in arm:
                raise ValueError(
                    f"arms.{side} is missing 'valid'."
                )

            if not isinstance(arm["valid"], bool):
                raise ValueError(
                    f"arms.{side}.valid must be bool."
                )

    # =================================================================
    # Hand validation
    # =================================================================

    @staticmethod
    def _validate_hands(hands: Any) -> None:
        if not isinstance(hands, Mapping):
            raise ValueError("hands must be a mapping.")

        for side in ("left", "right"):
            hand = hands.get(side)

            if hand is None:
                continue

            if not isinstance(hand, Mapping):
                raise ValueError(
                    f"hands.{side} must be a mapping."
                )

            valid = hand.get("valid")

            if valid is not None and not isinstance(valid, bool):
                raise ValueError(
                    f"hands.{side}.valid must be bool."
                )

            orientation = hand.get("orientation")

            if orientation is None:
                continue

            if not isinstance(orientation, Mapping):
                raise ValueError(
                    f"hands.{side}.orientation must be a mapping."
                )

            orientation_valid = orientation.get("valid")

            if orientation_valid is not None and not isinstance(
                orientation_valid,
                bool,
            ):
                raise ValueError(
                    f"hands.{side}.orientation.valid must be bool."
                )

            rotation_matrix = orientation.get("rotation_matrix")

            if rotation_matrix is not None:
                PoseReceiver._validate_rotation_matrix(
                    rotation_matrix,
                    f"hands.{side}.orientation.rotation_matrix",
                )

            quaternion = orientation.get("quaternion")

            if quaternion is not None:
                PoseReceiver._validate_quaternion(
                    quaternion,
                    f"hands.{side}.orientation.quaternion",
                )

    # =================================================================
    # Rotation validation
    # =================================================================

    @staticmethod
    def _validate_rotation_matrix(value: Any, name: str) -> None:
        matrix = np.asarray(value, dtype=np.float64)

        if matrix.shape != (3, 3):
            raise ValueError(
                f"{name} must have shape (3, 3), received {matrix.shape}."
            )

        if not np.all(np.isfinite(matrix)):
            raise ValueError(
                f"{name} contains non-finite values."
            )

        identity = np.eye(3, dtype=np.float64)

        if not np.allclose(
            matrix.T @ matrix,
            identity,
            atol=1.0e-4,
        ):
            raise ValueError(
                f"{name} must be orthonormal."
            )

        determinant = float(np.linalg.det(matrix))

        if not np.isclose(
            determinant,
            1.0,
            atol=1.0e-4,
        ):
            raise ValueError(
                f"{name} must have determinant +1, received {determinant}."
            )

    @staticmethod
    def _validate_quaternion(value: Any, name: str) -> None:
        quaternion = np.asarray(value, dtype=np.float64)

        if quaternion.shape != (4,):
            raise ValueError(
                f"{name} must have shape (4,), received {quaternion.shape}."
            )

        if not np.all(np.isfinite(quaternion)):
            raise ValueError(
                f"{name} contains non-finite values."
            )

        magnitude = float(np.linalg.norm(quaternion))

        if magnitude <= 1.0e-12:
            raise ValueError(
                f"{name} has near-zero magnitude."
            )

    # =================================================================
    # JSON decode
    # =================================================================

    @staticmethod
    def _decode_packet(payload: bytes) -> Dict[str, Any]:
        if not payload:
            raise ValueError(
                "Received an empty pose packet."
            )

        packet = json.loads(
            payload.decode("utf-8")
        )

        if not isinstance(packet, dict):
            raise ValueError(
                "Pose packet must decode to a JSON object."
            )

        return packet

    # =================================================================
    # Configuration validation
    # =================================================================

    def _validate_config(self) -> None:
        if not self.config.bind_host.strip():
            raise ValueError(
                "pose.receiver.bind_host must not be empty."
            )

        if not 1 <= self.config.bind_port <= 65535:
            raise ValueError(
                "pose.receiver.bind_port must be between 1 and 65535."
            )

        if self.config.socket_timeout_seconds <= 0.0:
            raise ValueError(
                "pose.receiver.socket_timeout_seconds must be positive."
            )

        if self.config.maximum_packet_size_bytes <= 0:
            raise ValueError(
                "pose.receiver.maximum_packet_size_bytes must be positive."
            )

    # =================================================================
    # Context manager
    # =================================================================

    def __enter__(self) -> "PoseReceiver":
        return self

    def __exit__(
        self,
        exception_type: Any,
        exception_value: Any,
        traceback: Any,
    ) -> None:
        self.close()