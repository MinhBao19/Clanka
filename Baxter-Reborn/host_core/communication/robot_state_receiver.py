from __future__ import annotations

import copy
import json
import math
import socket
import threading
import time

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12


# =====================================================================
# Receiver configuration
# =====================================================================

@dataclass(frozen=True)
class RobotStateReceiverSettings:
    bind_host: str
    bind_port: int
    socket_timeout_seconds: float
    state_timeout_seconds: float
    maximum_packet_size_bytes: int
    reject_out_of_order: bool
    require_semantic_points: bool
    require_endpoint_pose: bool

    # -----------------------------------------------------------------
    # New dual-arm configuration
    # -----------------------------------------------------------------

    expected_limbs: Tuple[str, ...] = ()

    expected_joint_names_by_limb: Optional[
        Mapping[str, Tuple[str, ...]]
    ] = None

    # -----------------------------------------------------------------
    # Legacy single-arm configuration
    # -----------------------------------------------------------------
    #
    # Kept temporarily so evaluation and any remaining single-arm code
    # do not immediately break while the controller is migrated.
    # -----------------------------------------------------------------

    expected_limb: Optional[str] = None
    expected_joint_names: Tuple[str, ...] = ()


# =====================================================================
# Collision state
# =====================================================================

@dataclass(frozen=True)
class CollisionState:
    available: bool
    self_collision: Optional[bool]
    environment_collision: Optional[bool]
    contacts: Tuple[Dict[str, Any], ...]
    minimum_clearance_m: Optional[float]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "self_collision": self.self_collision,
            "environment_collision": self.environment_collision,
            "contacts": [
                copy.deepcopy(contact)
                for contact in self.contacts
            ],
            "minimum_clearance_m": self.minimum_clearance_m,
        }


# =====================================================================
# Measured robot state
# =====================================================================

@dataclass(frozen=True)
class BaxterMeasuredState:
    limb: str

    sequence_id: int
    session_id: str

    source_timestamp: float
    receive_timestamp: float

    joint_names: Tuple[str, ...]
    joint_positions: FloatArray

    shoulder_position: FloatArray
    elbow_position: FloatArray
    wrist_position: FloatArray
    hand_position: Optional[FloatArray]

    semantic_points: FloatArray

    end_effector_position: Optional[FloatArray]
    end_effector_orientation_quaternion: Optional[FloatArray]
    end_effector_rotation: Optional[FloatArray]
    end_effector_frame_id: Optional[str]

    collision: CollisionState

    frame_id: str
    axis_convention: Optional[str]
    units: str

    raw_packet: Dict[str, Any]

    @property
    def age_seconds(self) -> float:
        return max(
            0.0,
            time.monotonic() - self.receive_timestamp,
        )

    @property
    def has_endpoint_pose(self) -> bool:
        return (
            self.end_effector_position is not None
            and self.end_effector_rotation is not None
        )

    @property
    def has_endpoint_quaternion(self) -> bool:
        return (
            self.end_effector_orientation_quaternion
            is not None
        )

    @property
    def has_collision_data(self) -> bool:
        return self.collision.available

    def joint_mapping(self) -> Dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(
                self.joint_names,
                self.joint_positions,
            )
        }

    def as_dict(self) -> Dict[str, Any]:
        return {
            "limb": self.limb,
            "sequence_id": self.sequence_id,
            "session_id": self.session_id,
            "source_timestamp": self.source_timestamp,
            "receive_timestamp": self.receive_timestamp,
            "age_seconds": self.age_seconds,

            "joint_names": list(
                self.joint_names
            ),

            "joint_positions": (
                self.joint_positions.tolist()
            ),

            "shoulder_position": (
                self.shoulder_position.tolist()
            ),

            "elbow_position": (
                self.elbow_position.tolist()
            ),

            "wrist_position": (
                self.wrist_position.tolist()
            ),

            "hand_position": (
                None
                if self.hand_position is None
                else self.hand_position.tolist()
            ),

            "semantic_points": (
                self.semantic_points.tolist()
            ),

            "end_effector_position": (
                None
                if self.end_effector_position is None
                else self.end_effector_position.tolist()
            ),

            "end_effector_orientation_quaternion": (
                None
                if self.end_effector_orientation_quaternion is None
                else self.end_effector_orientation_quaternion.tolist()
            ),

            "end_effector_rotation": (
                None
                if self.end_effector_rotation is None
                else self.end_effector_rotation.tolist()
            ),

            "end_effector_frame_id": (
                self.end_effector_frame_id
            ),

            "collision": (
                self.collision.as_dict()
            ),

            "frame_id": self.frame_id,
            "axis_convention": self.axis_convention,
            "units": self.units,
        }


# =====================================================================
# Shared robot-state receiver
# =====================================================================

class RobotStateReceiver:
    """
    Shared UDP receiver for Baxter measured-state packets.

    One UDP socket receives measured state for all enabled limbs.

    Each incoming packet still represents exactly one limb:

        {
            "limb": "left",
            ...
        }

    or:

        {
            "limb": "right",
            ...
        }

    The receiver stores independent latest states for both arms:

        latest_state("left")
        latest_state("right")

    Sequence tracking is also independent per limb.

    Legacy single-arm settings remain supported temporarily.
    """

    VALID_LIMBS = (
        "left",
        "right",
    )

    def __init__(
        self,
        settings: RobotStateReceiverSettings,
        on_state_accepted: Optional[
            Callable[[BaxterMeasuredState], None]
        ] = None,
    ) -> None:
        self.settings = settings
        self._on_state_accepted = on_state_accepted

        (
            self.expected_limbs,
            self.expected_joint_names_by_limb,
        ) = self._resolve_expected_limbs(
            settings
        )

        self._socket: Optional[
            socket.socket
        ] = None

        self._thread: Optional[
            threading.Thread
        ] = None

        self._stop_event = (
            threading.Event()
        )

        self._state_available = {
            limb: threading.Event()
            for limb in self.expected_limbs
        }

        self._lock = (
            threading.RLock()
        )

        # -------------------------------------------------------------
        # Per-limb latest states
        # -------------------------------------------------------------

        self._latest_states: Dict[
            str,
            Optional[BaxterMeasuredState],
        ] = {
            limb: None
            for limb in self.expected_limbs
        }

        # -------------------------------------------------------------
        # Per-limb sequence tracking
        # -------------------------------------------------------------

        self._last_sequence_ids: Dict[
            str,
            Optional[int],
        ] = {
            limb: None
            for limb in self.expected_limbs
        }

        self._last_session_ids: Dict[
            str,
            Optional[str],
        ] = {
            limb: None
            for limb in self.expected_limbs
        }

        # -------------------------------------------------------------
        # Global counters
        # -------------------------------------------------------------

        self.received_packets = 0
        self.accepted_packets = 0
        self.rejected_packets = 0

        self.out_of_order_packets = 0
        self.decode_errors = 0
        self.validation_errors = 0

        # -------------------------------------------------------------
        # Per-limb counters
        # -------------------------------------------------------------

        self.accepted_packets_by_limb = {
            limb: 0
            for limb in self.expected_limbs
        }

        self.out_of_order_packets_by_limb = {
            limb: 0
            for limb in self.expected_limbs
        }

        self.last_error: Optional[
            str
        ] = None

        self.last_source_address: Optional[
            Tuple[str, int]
        ] = None

        self._validate_settings()

    # =================================================================
    # Public state
    # =================================================================

    @property
    def is_running(
        self,
    ) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
        )

    @property
    def bind_address(
        self,
    ) -> Tuple[str, int]:
        return (
            self.settings.bind_host,
            self.settings.bind_port,
        )

    # =================================================================
    # Lifecycle
    # =================================================================

    def start(
        self,
    ) -> None:
        with self._lock:
            if self.is_running:
                return

            self._stop_event.clear()

            for event in (
                self._state_available.values()
            ):
                event.clear()

            udp_socket = socket.socket(
                socket.AF_INET,
                socket.SOCK_DGRAM,
            )

            try:
                udp_socket.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_REUSEADDR,
                    1,
                )

                udp_socket.bind(
                    self.bind_address
                )

                udp_socket.settimeout(
                    self.settings.socket_timeout_seconds
                )

            except Exception:
                udp_socket.close()
                raise

            self._socket = udp_socket

            self._thread = threading.Thread(
                target=self._receive_loop,
                name=(
                    "robot-state-receiver-{}".format(
                        self.settings.bind_port
                    )
                ),
                daemon=True,
            )

            self._thread.start()
        
        

    def close(
        self,
    ) -> None:
        self._stop_event.set()

        udp_socket = self._socket

        if udp_socket is not None:
            try:
                udp_socket.close()

            except OSError:
                pass

        receiver_thread = (
            self._thread
        )

        if (
            receiver_thread is not None
            and receiver_thread.is_alive()
        ):
            receiver_thread.join(
                timeout=2.0
            )

        with self._lock:
            self._socket = None
            self._thread = None

    # =================================================================
    # State access
    # =================================================================

    def wait_for_state(
        self,
        limb: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        require_fresh: bool = True,
    ) -> Optional[BaxterMeasuredState]:
        """
        Wait for measured state for one limb.

        For backward compatibility, limb may be omitted when only one
        limb is configured.
        """

        limb = self._resolve_requested_limb(
            limb
        )

        if timeout_seconds is not None:
            if (
                not np.isfinite(
                    timeout_seconds
                )
                or timeout_seconds < 0.0
            ):
                raise ValueError(
                    "timeout_seconds must be finite "
                    "and non-negative."
                )

        available = (
            self._state_available[
                limb
            ].wait(
                timeout=timeout_seconds
            )
        )

        if not available:
            return None

        return self.latest_state(
            limb=limb,
            require_fresh=require_fresh,
        )

    def latest_state(
        self,
        limb: Optional[str] = None,
        require_fresh: bool = True,
    ) -> Optional[BaxterMeasuredState]:
        """
        Return the latest state for one limb.

        For dual-arm controller usage:

            latest_state("left")
            latest_state("right")

        For legacy single-arm usage:

            latest_state()
        """

        limb = self._resolve_requested_limb(
            limb
        )

        with self._lock:
            state = self._latest_states[
                limb
            ]

            if state is None:
                return None

            if (
                require_fresh
                and not self._is_state_fresh(
                    state
                )
            ):
                return None

            return self._copy_state(
                state
            )


    def latest_states(
        self,
        require_fresh: bool = True,
    ) -> Dict[
        str,
        Optional[BaxterMeasuredState],
    ]:
        """
        Return states for all configured limbs.
        """

        return {
            limb: self.latest_state(
                limb=limb,
                require_fresh=require_fresh,
            )
            for limb in self.expected_limbs
        }

    def has_fresh_state(
        self,
        limb: Optional[str] = None,
    ) -> bool:
        return (
            self.latest_state(
                limb=limb,
                require_fresh=True,
            )
            is not None
        )

    def has_fresh_states(
        self,
    ) -> bool:
        """
        True only when every configured limb has fresh state.
        """

        return all(
            self.has_fresh_state(
                limb
            )
            for limb in self.expected_limbs
        )

    def reset_sequence_tracking(
        self,
        limb: Optional[str] = None,
    ) -> None:
        with self._lock:
            if limb is None:
                for current_limb in (
                    self.expected_limbs
                ):
                    self._last_sequence_ids[
                        current_limb
                    ] = None

                    self._last_session_ids[
                        current_limb
                    ] = None

                return

            limb = self._resolve_requested_limb(
                limb
            )

            self._last_sequence_ids[
                limb
            ] = None

            self._last_session_ids[
                limb
            ] = None

    def statistics(
        self,
    ) -> Dict[str, Any]:
        states = self.latest_states(
            require_fresh=False
        )

        per_limb = {}

        for limb, state in states.items():
            per_limb[limb] = {
                "accepted_packets": (
                    self.accepted_packets_by_limb[
                        limb
                    ]
                ),

                "out_of_order_packets": (
                    self.out_of_order_packets_by_limb[
                        limb
                    ]
                ),

                "has_state": (
                    state is not None
                ),

                "state_is_fresh": (
                    False
                    if state is None
                    else self._is_state_fresh(
                        state
                    )
                ),

                "latest_sequence_id": (
                    None
                    if state is None
                    else state.sequence_id
                ),

                "latest_session_id": (
                    None
                    if state is None
                    else state.session_id
                ),

                "latest_state_age_seconds": (
                    None
                    if state is None
                    else state.age_seconds
                ),

                "latest_has_endpoint_pose": (
                    False
                    if state is None
                    else state.has_endpoint_pose
                ),

                "latest_has_collision_data": (
                    False
                    if state is None
                    else state.has_collision_data
                ),
            }

        return {
            "expected_limbs": list(
                self.expected_limbs
            ),

            "received_packets": (
                self.received_packets
            ),

            "accepted_packets": (
                self.accepted_packets
            ),

            "rejected_packets": (
                self.rejected_packets
            ),

            "out_of_order_packets": (
                self.out_of_order_packets
            ),

            "decode_errors": (
                self.decode_errors
            ),

            "validation_errors": (
                self.validation_errors
            ),

            "last_error": (
                self.last_error
            ),

            "last_source_address": (
                self.last_source_address
            ),

            "limbs": per_limb,
        }

    # =================================================================
    # Background receive loop
    # =================================================================

    def _receive_loop(
        self,
    ) -> None:
        while not self._stop_event.is_set():
            udp_socket = self._socket

            if udp_socket is None:
                break

            try:
                (
                    payload,
                    source_address,
                ) = udp_socket.recvfrom(
                    self.settings.maximum_packet_size_bytes
                )

            except socket.timeout:
                continue

            except OSError:
                if self._stop_event.is_set():
                    break

                self.last_error = (
                    "Robot-state socket closed unexpectedly."
                )

                break

            self.received_packets += 1

            self.last_source_address = (
                source_address
            )

            receive_timestamp = (
                time.monotonic()
            )

            try:
                packet = self._decode_packet(
                    payload
                )

            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                TypeError,
            ) as error:
                self.decode_errors += 1
                self.rejected_packets += 1
                self.last_error = str(
                    error
                )

                continue

            try:
                state = self._validate_packet(
                    packet,
                    receive_timestamp,
                )

                self._check_sequence(
                    state
                )

            except (
                KeyError,
                TypeError,
                ValueError,
            ) as error:
                self.validation_errors += 1
                self.rejected_packets += 1
                self.last_error = str(
                    error
                )

                continue

            limb = state.limb

            with self._lock:
                self._latest_states[
                    limb
                ] = state

                self._last_sequence_ids[
                    limb
                ] = state.sequence_id

                self._last_session_ids[
                    limb
                ] = state.session_id

                self.accepted_packets += 1

                self.accepted_packets_by_limb[
                    limb
                ] += 1

                self.last_error = None

                self._state_available[
                    limb
                ].set()

            if self._on_state_accepted is not None:
                try:
                    self._on_state_accepted(
                        self._copy_state(state)
                    )
                except Exception as error:
                    self.last_error = (
                        "Robot-state callback failed: "
                        + str(error)
                    )

    # =================================================================
    # Sequence handling
    # =================================================================

    def _check_sequence(
        self,
        state: BaxterMeasuredState,
    ) -> None:
        if not self.settings.reject_out_of_order:
            return

        limb = state.limb

        last_session_id = (
            self._last_session_ids[
                limb
            ]
        )

        last_sequence_id = (
            self._last_sequence_ids[
                limb
            ]
        )

        if last_session_id is None:
            return

        if (
            state.session_id
            != last_session_id
        ):
            return

        if last_sequence_id is None:
            return

        if (
            state.sequence_id
            <= last_sequence_id
        ):
            self.out_of_order_packets += 1

            self.out_of_order_packets_by_limb[
                limb
            ] += 1

            raise ValueError(
                "Out-of-order {} robot state: "
                "sequence {} is not newer than {} "
                "for session '{}'.".format(
                    limb,
                    state.sequence_id,
                    last_sequence_id,
                    state.session_id,
                )
            )

    # =================================================================
    # Packet validation
    # =================================================================

    def _validate_packet(
        self,
        packet: Mapping[str, Any],
        receive_timestamp: float,
    ) -> BaxterMeasuredState:
        message_type = packet.get(
            "message_type",
            packet.get(
                "type"
            ),
        )

        if message_type not in {
            "baxter_robot_state",
            "robot_state",
        }:
            raise ValueError(
                "Unsupported message_type '{}'."
                .format(
                    message_type
                )
            )

        limb = str(
            packet.get(
                "limb",
                "",
            )
        ).strip().lower()

        if limb not in self.expected_limbs:
            raise ValueError(
                "Unexpected robot-state limb '{}'. "
                "Expected one of: {}.".format(
                    limb,
                    ", ".join(
                        self.expected_limbs
                    ),
                )
            )

        expected_joint_names = (
            self.expected_joint_names_by_limb[
                limb
            ]
        )

        sequence_id = self._as_integer(
            packet.get(
                "sequence_id"
            ),
            "sequence_id",
        )

        session_id = str(
            packet.get(
                "session_id",
                "legacy_session",
            )
        ).strip()

        if not session_id:
            raise ValueError(
                "session_id must not be empty."
            )

        timestamp_value = packet.get(
            "timestamp",
            packet.get(
                "source_timestamp"
            ),
        )

        source_timestamp = self._as_float(
            timestamp_value,
            "timestamp",
        )

        joint_positions = (
            self._parse_joint_positions(
                packet=packet,
                expected_joint_names=expected_joint_names,
            )
        )

        (
            shoulder_position,
            elbow_position,
            wrist_position,
            hand_position,
            semantic_points,
        ) = self._parse_semantic_points(
            packet
        )

        (
            end_effector_position,
            end_effector_quaternion,
            end_effector_rotation,
            end_effector_frame_id,
        ) = self._parse_endpoint_pose(
            packet
        )

        if (
            self.settings.require_endpoint_pose
            and (
                end_effector_position is None
                or end_effector_rotation is None
            )
        ):
            raise ValueError(
                "Packet does not contain the required "
                "end-effector position and orientation."
            )

        collision = (
            self._parse_collision_state(
                packet
            )
        )

        coordinate_system = packet.get(
            "coordinate_system",
            {},
        )

        if coordinate_system is None:
            coordinate_system = {}

        if not isinstance(
            coordinate_system,
            Mapping,
        ):
            raise ValueError(
                "coordinate_system must be an object."
            )

        frame_id = str(
            packet.get(
                "frame_id",
                coordinate_system.get(
                    "frame_id",
                    "unknown",
                ),
            )
        )

        units = str(
            packet.get(
                "units",
                coordinate_system.get(
                    "units",
                    "metres",
                ),
            )
        ).strip().lower()

        if units not in {
            "metres",
            "meters",
            "m",
        }:
            raise ValueError(
                "Robot-state positions must be in "
                "metres, received '{}'.".format(
                    units
                )
            )

        axis_value = packet.get(
            "axis_convention",
            coordinate_system.get(
                "axis_convention"
            ),
        )

        axis_convention = (
            None
            if axis_value is None
            else str(
                axis_value
            )
        )

        return BaxterMeasuredState(
            limb=limb,

            sequence_id=sequence_id,
            session_id=session_id,

            source_timestamp=source_timestamp,
            receive_timestamp=float(
                receive_timestamp
            ),

            joint_names=(
                expected_joint_names
            ),

            joint_positions=(
                joint_positions
            ),

            shoulder_position=(
                shoulder_position
            ),

            elbow_position=(
                elbow_position
            ),

            wrist_position=(
                wrist_position
            ),

            hand_position=(
                hand_position
            ),

            semantic_points=(
                semantic_points
            ),

            end_effector_position=(
                end_effector_position
            ),

            end_effector_orientation_quaternion=(
                end_effector_quaternion
            ),

            end_effector_rotation=(
                end_effector_rotation
            ),

            end_effector_frame_id=(
                end_effector_frame_id
            ),

            collision=collision,

            frame_id=frame_id,
            axis_convention=axis_convention,
            units="metres",

            raw_packet=copy.deepcopy(
                dict(packet)
            ),
        )

    # =================================================================
    # Joint positions
    # =================================================================

    def _parse_joint_positions(
        self,
        packet: Mapping[str, Any],
        expected_joint_names: Tuple[str, ...],
    ) -> FloatArray:
        value = packet.get(
            "joint_positions"
        )

        if value is None:
            joints = packet.get(
                "joints"
            )

            if isinstance(
                joints,
                Mapping,
            ):
                value = joints.get(
                    "positions",
                    joints,
                )

        if value is None:
            raise ValueError(
                "Packet is missing joint_positions."
            )

        if isinstance(
            value,
            Mapping,
        ):
            missing = [
                name
                for name in expected_joint_names
                if name not in value
            ]

            if missing:
                raise ValueError(
                    "joint_positions is missing joints: "
                    + ", ".join(
                        missing
                    )
                    + "."
                )

            converted = np.asarray(
                [
                    value[name]
                    for name
                    in expected_joint_names
                ],
                dtype=np.float64,
            )

        else:
            converted = np.asarray(
                value,
                dtype=np.float64,
            )

        expected_shape = (
            len(
                expected_joint_names
            ),
        )

        if (
            converted.shape
            != expected_shape
        ):
            raise ValueError(
                "joint_positions must have shape {}, "
                "received {}.".format(
                    expected_shape,
                    converted.shape,
                )
            )

        if not np.all(
            np.isfinite(
                converted
            )
        ):
            raise ValueError(
                "joint_positions contains non-finite values."
            )

        return converted.copy()

    # =================================================================
    # Semantic points
    # =================================================================

    def _parse_semantic_points(
        self,
        packet: Mapping[str, Any],
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        Optional[FloatArray],
        FloatArray,
    ]:
        points_value = packet.get(
            "points",
            packet.get(
                "semantic_points"
            ),
        )

        if points_value is None:
            if self.settings.require_semantic_points:
                raise ValueError(
                    "Packet is missing semantic arm points."
                )

            zero = np.zeros(
                3,
                dtype=np.float64,
            )

            return (
                zero.copy(),
                zero.copy(),
                zero.copy(),
                None,
                np.stack(
                    (
                        zero,
                        zero,
                        zero,
                    ),
                    axis=0,
                ),
            )

        if isinstance(
            points_value,
            Mapping,
        ):
            shoulder = (
                self._extract_semantic_point(
                    points_value,
                    "shoulder",
                )
            )

            elbow = (
                self._extract_semantic_point(
                    points_value,
                    "elbow",
                )
            )

            wrist = (
                self._extract_semantic_point(
                    points_value,
                    "wrist",
                )
            )

            hand_raw = points_value.get(
                "hand",
                points_value.get(
                    "end_effector"
                ),
            )

            hand = (
                None
                if hand_raw is None
                else self._semantic_point_value(
                    hand_raw,
                    "points.hand",
                )
            )

            ordered = [
                shoulder,
                elbow,
                wrist,
            ]

            if hand is not None:
                ordered.append(
                    hand
                )

            return (
                shoulder,
                elbow,
                wrist,
                hand,
                np.stack(
                    ordered,
                    axis=0,
                ),
            )

        points = np.asarray(
            points_value,
            dtype=np.float64,
        )

        if (
            points.ndim != 2
            or points.shape[1] != 3
        ):
            raise ValueError(
                "semantic_points must have shape "
                "(N, 3), received {}.".format(
                    points.shape
                )
            )

        if points.shape[0] < 3:
            raise ValueError(
                "semantic_points must contain at least "
                "shoulder, elbow, and wrist."
            )

        if not np.all(
            np.isfinite(
                points
            )
        ):
            raise ValueError(
                "semantic_points contains non-finite values."
            )

        shoulder = (
            points[0].copy()
        )

        elbow = (
            points[1].copy()
        )

        wrist = (
            points[2].copy()
        )

        hand = (
            None
            if points.shape[0] < 4
            else points[3].copy()
        )

        return (
            shoulder,
            elbow,
            wrist,
            hand,
            points.copy(),
        )

    def _extract_semantic_point(
        self,
        points: Mapping[str, Any],
        name: str,
    ) -> FloatArray:
        if name not in points:
            raise ValueError(
                "points is missing '{}'.".format(
                    name
                )
            )

        return self._semantic_point_value(
            points[name],
            "points.{}".format(
                name
            ),
        )

    def _semantic_point_value(
        self,
        value: Any,
        name: str,
    ) -> FloatArray:
        if isinstance(
            value,
            Mapping,
        ):
            if "position" not in value:
                raise ValueError(
                    "{} is missing position.".format(
                        name
                    )
                )

            value = value[
                "position"
            ]

        return self._as_point(
            value,
            name,
        )

    # =================================================================
    # End-effector pose
    # =================================================================

    def _parse_endpoint_pose(
        self,
        packet: Mapping[str, Any],
    ) -> tuple[
        Optional[FloatArray],
        Optional[FloatArray],
        Optional[FloatArray],
        Optional[str],
    ]:
        endpoint = packet.get(
            "end_effector",
            packet.get(
                "endpoint_pose"
            ),
        )

        if endpoint is None:
            return (
                None,
                None,
                None,
                None,
            )

        if not isinstance(
            endpoint,
            Mapping,
        ):
            raise ValueError(
                "end_effector must be an object."
            )

        position_value = endpoint.get(
            "position"
        )

        quaternion_value = endpoint.get(
            "orientation_quaternion",
            endpoint.get(
                "quaternion"
            ),
        )

        rotation_value = endpoint.get(
            "rotation_matrix",
            endpoint.get(
                "rotation"
            ),
        )

        frame_value = endpoint.get(
            "frame_id"
        )

        position = (
            None
            if position_value is None
            else self._as_point(
                position_value,
                "end_effector.position",
            )
        )

        quaternion = (
            None
            if quaternion_value is None
            else self._as_quaternion(
                quaternion_value,
                "end_effector.orientation_quaternion",
            )
        )

        rotation = (
            None
            if rotation_value is None
            else self._as_rotation_matrix(
                rotation_value,
                "end_effector.rotation_matrix",
            )
        )

        if (
            rotation is None
            and quaternion is not None
        ):
            rotation = (
                self._quaternion_to_rotation_matrix(
                    quaternion
                )
            )

        if (
            quaternion is None
            and rotation is not None
        ):
            quaternion = (
                self._rotation_matrix_to_quaternion(
                    rotation
                )
            )

        if (
            quaternion is not None
            and rotation is not None
        ):
            quaternion_rotation = (
                self._quaternion_to_rotation_matrix(
                    quaternion
                )
            )

            if not np.allclose(
                quaternion_rotation,
                rotation,
                atol=1.0e-4,
            ):
                raise ValueError(
                    "end_effector quaternion and "
                    "rotation_matrix represent different orientations."
                )

        frame_id = (
            None
            if frame_value is None
            else str(
                frame_value
            )
        )

        return (
            position,
            quaternion,
            rotation,
            frame_id,
        )

    # =================================================================
    # Collision
    # =================================================================

    def _parse_collision_state(
        self,
        packet: Mapping[str, Any],
    ) -> CollisionState:
        value = packet.get(
            "collision"
        )

        if value is None:
            return CollisionState(
                available=False,
                self_collision=None,
                environment_collision=None,
                contacts=(),
                minimum_clearance_m=None,
            )

        if not isinstance(
            value,
            Mapping,
        ):
            raise ValueError(
                "collision must be an object."
            )

        available_value = value.get(
            "available",
            True,
        )

        if not isinstance(
            available_value,
            bool,
        ):
            raise ValueError(
                "collision.available must be bool."
            )

        self_collision = (
            self._optional_bool(
                value.get(
                    "self_collision"
                ),
                "collision.self_collision",
            )
        )

        environment_collision = (
            self._optional_bool(
                value.get(
                    "environment_collision"
                ),
                "collision.environment_collision",
            )
        )

        minimum_clearance = (
            self._optional_non_negative_float(
                value.get(
                    "minimum_clearance_m"
                ),
                "collision.minimum_clearance_m",
            )
        )

        contacts_value = value.get(
            "contacts",
            [],
        )

        if contacts_value is None:
            contacts_value = []

        if (
            not isinstance(
                contacts_value,
                Sequence,
            )
            or isinstance(
                contacts_value,
                (
                    str,
                    bytes,
                ),
            )
        ):
            raise ValueError(
                "collision.contacts must be a list."
            )

        contacts = []

        for index, contact in enumerate(
            contacts_value
        ):
            if not isinstance(
                contact,
                Mapping,
            ):
                raise ValueError(
                    "collision.contacts[{}] must "
                    "be an object.".format(
                        index
                    )
                )

            contacts.append(
                copy.deepcopy(
                    dict(
                        contact
                    )
                )
            )

        contains_data = (
            self_collision is not None
            or environment_collision is not None
            or minimum_clearance is not None
            or len(
                contacts
            ) > 0
        )

        available = bool(
            available_value
            and contains_data
        )

        return CollisionState(
            available=available,
            self_collision=self_collision,
            environment_collision=environment_collision,
            contacts=tuple(
                contacts
            ),
            minimum_clearance_m=minimum_clearance,
        )

    # =================================================================
    # Freshness
    # =================================================================

    def _is_state_fresh(
        self,
        state: BaxterMeasuredState,
    ) -> bool:
        return (
            state.age_seconds
            <= self.settings.state_timeout_seconds
        )

    # =================================================================
    # Limb resolution
    # =================================================================

    def _resolve_requested_limb(
        self,
        limb: Optional[str],
    ) -> str:
        if limb is None:
            if len(
                self.expected_limbs
            ) == 1:
                return (
                    self.expected_limbs[0]
                )

            raise ValueError(
                "limb must be specified when RobotStateReceiver "
                "is configured for multiple limbs."
            )

        normalized = str(
            limb
        ).strip().lower()

        if normalized not in self.expected_limbs:
            raise ValueError(
                "Limb '{}' is not configured in this receiver. "
                "Expected limbs: {}.".format(
                    normalized,
                    ", ".join(
                        self.expected_limbs
                    ),
                )
            )

        return normalized

    @classmethod
    def _resolve_expected_limbs(
        cls,
        settings: RobotStateReceiverSettings,
    ) -> tuple[
        Tuple[str, ...],
        Dict[str, Tuple[str, ...]],
    ]:
        # -------------------------------------------------------------
        # Preferred dual-arm configuration
        # -------------------------------------------------------------

        if settings.expected_limbs:
            limbs = tuple(
                str(
                    limb
                ).strip().lower()
                for limb
                in settings.expected_limbs
            )

            if (
                settings.expected_joint_names_by_limb
                is None
            ):
                raise ValueError(
                    "expected_joint_names_by_limb is required "
                    "when expected_limbs is supplied."
                )

            joint_names_by_limb = {
                limb: tuple(
                    settings.expected_joint_names_by_limb[
                        limb
                    ]
                )
                for limb in limbs
            }

            return (
                limbs,
                joint_names_by_limb,
            )

        # -------------------------------------------------------------
        # Legacy single-arm configuration
        # -------------------------------------------------------------

        if settings.expected_limb is None:
            raise ValueError(
                "Either expected_limbs or expected_limb "
                "must be configured."
            )

        limb = str(
            settings.expected_limb
        ).strip().lower()

        return (
            (
                limb,
            ),
            {
                limb: tuple(
                    settings.expected_joint_names
                )
            },
        )

    # =================================================================
    # JSON
    # =================================================================

    @staticmethod
    def _decode_packet(
        payload: bytes,
    ) -> Dict[str, Any]:
        if not payload:
            raise ValueError(
                "Received an empty robot-state packet."
            )

        decoded = json.loads(
            payload.decode(
                "utf-8"
            )
        )

        if not isinstance(
            decoded,
            dict,
        ):
            raise ValueError(
                "Robot-state packet must decode "
                "to a JSON object."
            )

        return decoded

    # =================================================================
    # Scalar validation
    # =================================================================

    @staticmethod
    def _as_integer(
        value: Any,
        name: str,
    ) -> int:
        if isinstance(
            value,
            bool,
        ):
            raise ValueError(
                "{} must be an integer.".format(
                    name
                )
            )

        try:
            converted = int(
                value
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                "{} must be an integer.".format(
                    name
                )
            ) from error

        if converted < 0:
            raise ValueError(
                "{} must be non-negative.".format(
                    name
                )
            )

        if (
            isinstance(
                value,
                float,
            )
            and not value.is_integer()
        ):
            raise ValueError(
                "{} must contain an integer value."
                .format(
                    name
                )
            )

        return converted

    @staticmethod
    def _as_float(
        value: Any,
        name: str,
    ) -> float:
        try:
            converted = float(
                value
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                "{} must be a finite number."
                .format(
                    name
                )
            ) from error

        if not np.isfinite(
            converted
        ):
            raise ValueError(
                "{} must be finite.".format(
                    name
                )
            )

        return converted

    @staticmethod
    def _optional_bool(
        value: Any,
        name: str,
    ) -> Optional[bool]:
        if value is None:
            return None

        if not isinstance(
            value,
            bool,
        ):
            raise ValueError(
                "{} must be bool or null."
                .format(
                    name
                )
            )

        return value

    @staticmethod
    def _optional_non_negative_float(
        value: Any,
        name: str,
    ) -> Optional[float]:
        if value is None:
            return None

        converted = float(
            value
        )

        if not np.isfinite(
            converted
        ):
            raise ValueError(
                "{} must be finite.".format(
                    name
                )
            )

        if converted < 0.0:
            raise ValueError(
                "{} must be non-negative."
                .format(
                    name
                )
            )

        return converted

    # =================================================================
    # Points
    # =================================================================

    @staticmethod
    def _as_point(
        value: Any,
        name: str,
    ) -> FloatArray:
        point = np.asarray(
            value,
            dtype=np.float64,
        )

        if point.shape != (
            3,
        ):
            raise ValueError(
                "{} must have shape (3,), "
                "received {}.".format(
                    name,
                    point.shape,
                )
            )

        if not np.all(
            np.isfinite(
                point
            )
        ):
            raise ValueError(
                "{} contains non-finite values."
                .format(
                    name
                )
            )

        return point.copy()

    # =================================================================
    # Quaternion
    # =================================================================

    @staticmethod
    def _as_quaternion(
        value: Any,
        name: str,
    ) -> FloatArray:
        quaternion = np.asarray(
            value,
            dtype=np.float64,
        )

        if quaternion.shape != (
            4,
        ):
            raise ValueError(
                "{} must have shape (4,), "
                "received {}.".format(
                    name,
                    quaternion.shape,
                )
            )

        if not np.all(
            np.isfinite(
                quaternion
            )
        ):
            raise ValueError(
                "{} contains non-finite values."
                .format(
                    name
                )
            )

        magnitude = float(
            np.linalg.norm(
                quaternion
            )
        )

        if magnitude <= _EPSILON:
            raise ValueError(
                "{} has near-zero magnitude."
                .format(
                    name
                )
            )

        return (
            quaternion
            / magnitude
        )

    @staticmethod
    def _quaternion_to_rotation_matrix(
        quaternion: FloatArray,
    ) -> FloatArray:
        q = np.asarray(
            quaternion,
            dtype=np.float64,
        )

        q = (
            q
            / np.linalg.norm(
                q
            )
        )

        x = float(
            q[0]
        )

        y = float(
            q[1]
        )

        z = float(
            q[2]
        )

        w = float(
            q[3]
        )

        return np.asarray(
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _rotation_matrix_to_quaternion(
        rotation: FloatArray,
    ) -> FloatArray:
        matrix = np.asarray(
            rotation,
            dtype=np.float64,
        )

        trace = float(
            np.trace(
                matrix
            )
        )

        if trace > 0.0:
            s = (
                math.sqrt(
                    trace + 1.0
                )
                * 2.0
            )

            w = 0.25 * s
            x = (
                matrix[2, 1]
                - matrix[1, 2]
            ) / s

            y = (
                matrix[0, 2]
                - matrix[2, 0]
            ) / s

            z = (
                matrix[1, 0]
                - matrix[0, 1]
            ) / s

        elif (
            matrix[0, 0]
            > matrix[1, 1]
            and matrix[0, 0]
            > matrix[2, 2]
        ):
            s = math.sqrt(
                1.0
                + matrix[0, 0]
                - matrix[1, 1]
                - matrix[2, 2]
            ) * 2.0

            w = (
                matrix[2, 1]
                - matrix[1, 2]
            ) / s

            x = 0.25 * s

            y = (
                matrix[0, 1]
                + matrix[1, 0]
            ) / s

            z = (
                matrix[0, 2]
                + matrix[2, 0]
            ) / s

        elif (
            matrix[1, 1]
            > matrix[2, 2]
        ):
            s = math.sqrt(
                1.0
                + matrix[1, 1]
                - matrix[0, 0]
                - matrix[2, 2]
            ) * 2.0

            w = (
                matrix[0, 2]
                - matrix[2, 0]
            ) / s

            x = (
                matrix[0, 1]
                + matrix[1, 0]
            ) / s

            y = 0.25 * s

            z = (
                matrix[1, 2]
                + matrix[2, 1]
            ) / s

        else:
            s = math.sqrt(
                1.0
                + matrix[2, 2]
                - matrix[0, 0]
                - matrix[1, 1]
            ) * 2.0

            w = (
                matrix[1, 0]
                - matrix[0, 1]
            ) / s

            x = (
                matrix[0, 2]
                + matrix[2, 0]
            ) / s

            y = (
                matrix[1, 2]
                + matrix[2, 1]
            ) / s

            z = 0.25 * s

        quaternion = np.asarray(
            [
                x,
                y,
                z,
                w,
            ],
            dtype=np.float64,
        )

        magnitude = float(
            np.linalg.norm(
                quaternion
            )
        )

        if magnitude <= _EPSILON:
            raise ValueError(
                "Rotation matrix produced a "
                "near-zero quaternion."
            )

        return (
            quaternion
            / magnitude
        )

    # =================================================================
    # Rotation matrix
    # =================================================================

    @staticmethod
    def _as_rotation_matrix(
        value: Any,
        name: str,
    ) -> FloatArray:
        matrix = np.asarray(
            value,
            dtype=np.float64,
        )

        if matrix.shape != (
            3,
            3,
        ):
            raise ValueError(
                "{} must have shape (3, 3), "
                "received {}.".format(
                    name,
                    matrix.shape,
                )
            )

        if not np.all(
            np.isfinite(
                matrix
            )
        ):
            raise ValueError(
                "{} contains non-finite values."
                .format(
                    name
                )
            )

        identity = np.eye(
            3,
            dtype=np.float64,
        )

        if not np.allclose(
            matrix.T @ matrix,
            identity,
            atol=1.0e-4,
        ):
            raise ValueError(
                "{} must be orthonormal."
                .format(
                    name
                )
            )

        determinant = float(
            np.linalg.det(
                matrix
            )
        )

        if not np.isclose(
            determinant,
            1.0,
            atol=1.0e-4,
        ):
            raise ValueError(
                "{} must have determinant +1, "
                "received {}.".format(
                    name,
                    determinant,
                )
            )

        return matrix.copy()

    # =================================================================
    # Configuration validation
    # =================================================================

    def _validate_settings(
        self,
    ) -> None:
        if not self.settings.bind_host.strip():
            raise ValueError(
                "bind_host must not be empty."
            )

        if not (
            1
            <= self.settings.bind_port
            <= 65535
        ):
            raise ValueError(
                "bind_port must be between 1 and 65535."
            )

        if (
            self.settings.socket_timeout_seconds
            <= 0.0
        ):
            raise ValueError(
                "socket_timeout_seconds must be positive."
            )

        if (
            self.settings.state_timeout_seconds
            <= 0.0
        ):
            raise ValueError(
                "state_timeout_seconds must be positive."
            )

        if (
            self.settings.maximum_packet_size_bytes
            <= 0
        ):
            raise ValueError(
                "maximum_packet_size_bytes must be positive."
            )

        if not self.expected_limbs:
            raise ValueError(
                "At least one expected limb must be configured."
            )

        if (
            len(
                set(
                    self.expected_limbs
                )
            )
            != len(
                self.expected_limbs
            )
        ):
            raise ValueError(
                "expected_limbs must not contain duplicates."
            )

        for limb in self.expected_limbs:
            if limb not in self.VALID_LIMBS:
                raise ValueError(
                    "Unsupported expected limb '{}'."
                    .format(
                        limb
                    )
                )

            names = (
                self.expected_joint_names_by_limb.get(
                    limb
                )
            )

            if not names:
                raise ValueError(
                    "Expected joint names for limb '{}' "
                    "must not be empty.".format(
                        limb
                    )
                )

            if len(
                set(
                    names
                )
            ) != len(
                names
            ):
                raise ValueError(
                    "Expected joint names for limb '{}' "
                    "must be unique.".format(
                        limb
                    )
                )

    # =================================================================
    # Copying
    # =================================================================

    @staticmethod
    def _copy_state(
        state: BaxterMeasuredState,
    ) -> BaxterMeasuredState:
        return BaxterMeasuredState(
            limb=state.limb,

            sequence_id=state.sequence_id,
            session_id=state.session_id,

            source_timestamp=state.source_timestamp,
            receive_timestamp=state.receive_timestamp,

            joint_names=tuple(
                state.joint_names
            ),

            joint_positions=(
                state.joint_positions.copy()
            ),

            shoulder_position=(
                state.shoulder_position.copy()
            ),

            elbow_position=(
                state.elbow_position.copy()
            ),

            wrist_position=(
                state.wrist_position.copy()
            ),

            hand_position=(
                None
                if state.hand_position is None
                else state.hand_position.copy()
            ),

            semantic_points=(
                state.semantic_points.copy()
            ),

            end_effector_position=(
                None
                if state.end_effector_position is None
                else state.end_effector_position.copy()
            ),

            end_effector_orientation_quaternion=(
                None
                if state.end_effector_orientation_quaternion is None
                else state.end_effector_orientation_quaternion.copy()
            ),

            end_effector_rotation=(
                None
                if state.end_effector_rotation is None
                else state.end_effector_rotation.copy()
            ),

            end_effector_frame_id=(
                state.end_effector_frame_id
            ),

            collision=CollisionState(
                available=(
                    state.collision.available
                ),

                self_collision=(
                    state.collision.self_collision
                ),

                environment_collision=(
                    state.collision.environment_collision
                ),

                contacts=tuple(
                    copy.deepcopy(
                        contact
                    )
                    for contact
                    in state.collision.contacts
                ),

                minimum_clearance_m=(
                    state.collision.minimum_clearance_m
                ),
            ),

            frame_id=state.frame_id,

            axis_convention=(
                state.axis_convention
            ),

            units=state.units,

            raw_packet=copy.deepcopy(
                state.raw_packet
            ),
        )

    # =================================================================
    # Context manager
    # =================================================================

    def __enter__(
        self,
    ) -> "RobotStateReceiver":
        self.start()
        return self

    def __exit__(
        self,
        exception_type: Any,
        exception_value: Any,
        traceback: Any,
    ) -> None:
        self.close()