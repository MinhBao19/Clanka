from __future__ import annotations

import json
import math
import socket
import time

from typing import Dict, Mapping, Optional


class JointCommandPublisher:
    """
    Publish Baxter joint-position commands over UDP.

    Supports independent left-arm and right-arm command streams.

    Both limbs may use the same UDP destination. Each command packet
    contains its target limb, allowing the ROS-side receiver to route
    the command appropriately.

    Rate limiting is maintained independently for each limb so that a
    left-arm command does not suppress a right-arm command sent during
    the same controller cycle.
    """

    VALID_LIMBS = (
        "left",
        "right",
    )

    def __init__(
        self,
        destination_host: str,
        destination_port: int,
        max_fps: float = 20.0,
        enabled: bool = True,
    ) -> None:
        if not isinstance(
            destination_host,
            str,
        ):
            raise TypeError(
                "destination_host must be a string."
            )

        if not destination_host.strip():
            raise ValueError(
                "destination_host must not be empty."
            )

        if not isinstance(
            destination_port,
            int,
        ):
            raise TypeError(
                "destination_port must be an integer."
            )

        if not (
            1
            <= destination_port
            <= 65535
        ):
            raise ValueError(
                "destination_port must be between 1 and 65535."
            )

        max_fps = float(
            max_fps
        )

        if (
            not math.isfinite(max_fps)
            or max_fps <= 0.0
        ):
            raise ValueError(
                "max_fps must be positive and finite."
            )

        self.destination = (
            destination_host,
            destination_port,
        )

        self.minimum_interval = (
            1.0
            / max_fps
        )

        self.enabled = bool(
            enabled
        )

        self.socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM,
        )

        # -------------------------------------------------------------
        # Global packet sequence
        # -------------------------------------------------------------
        #
        # Sequence IDs remain global because both limbs share one UDP
        # command stream.
        # -------------------------------------------------------------

        self.sequence_id = 0

        # -------------------------------------------------------------
        # Per-limb timing
        # -------------------------------------------------------------
        #
        # IMPORTANT:
        #
        # Do not use one global last_send_time.
        #
        # The controller will normally do:
        #
        #     publish(left)
        #     publish(right)
        #
        # almost immediately one after another.
        #
        # A global timer would therefore accept the left command and
        # incorrectly rate-limit the right command.
        # -------------------------------------------------------------

        self.last_send_time: Dict[str, float] = {
            "left": 0.0,
            "right": 0.0,
        }

        # -------------------------------------------------------------
        # Diagnostics
        # -------------------------------------------------------------

        self.last_packet: Optional[
            Dict[str, object]
        ] = None

        self.last_packet_by_limb: Dict[
            str,
            Optional[Dict[str, object]],
        ] = {
            "left": None,
            "right": None,
        }

        self.sent_packets = 0

        self.sent_packets_by_limb: Dict[
            str,
            int,
        ] = {
            "left": 0,
            "right": 0,
        }

        self.rate_limited_packets = 0

        self.rate_limited_packets_by_limb: Dict[
            str,
            int,
        ] = {
            "left": 0,
            "right": 0,
        }

        self.disabled_packets = 0

        self.disabled_packets_by_limb: Dict[
            str,
            int,
        ] = {
            "left": 0,
            "right": 0,
        }

    # =================================================================
    # Public interface
    # =================================================================

    def publish(
        self,
        limb: str,
        joint_positions: Mapping[str, float],
        source_timestamp: float,
        source_sequence_id: Optional[int] = None,
        source_confidence: float = 1.0,
        hold: bool = False,
    ) -> bool:
        """
        Publish one robot joint-position command.

        Args:
            limb:
                "left" or "right".

            joint_positions:
                Joint-name -> target-position mapping for that limb.

            source_timestamp:
                Timestamp of the human pose that generated this command.

            source_sequence_id:
                Sequence ID of the human pose.

            source_confidence:
                Confidence associated with the processed human arm.

            hold:
                True when retransmitting the most recent safe command.

        Returns:
            True:
                UDP packet was transmitted.

            False:
                Publisher is disabled or this limb was rate-limited.
        """

        limb = self._validate_limb(
            limb
        )

        self._validate_joint_positions(
            limb=limb,
            joint_positions=joint_positions,
        )

        source_timestamp = (
            self._validate_timestamp(
                source_timestamp
            )
        )

        source_sequence_id = (
            self._validate_optional_sequence_id(
                source_sequence_id
            )
        )

        source_confidence = (
            self._validate_confidence(
                source_confidence
            )
        )

        if not isinstance(
            hold,
            bool,
        ):
            raise TypeError(
                "hold must be bool."
            )

        current_time = time.monotonic()

        elapsed = (
            current_time
            - self.last_send_time[limb]
        )

        if (
            elapsed
            < self.minimum_interval
        ):
            self.rate_limited_packets += 1

            self.rate_limited_packets_by_limb[
                limb
            ] += 1

            return False

        packet = self.build_packet(
            limb=limb,
            joint_positions=joint_positions,
            source_timestamp=source_timestamp,
            source_sequence_id=source_sequence_id,
            source_confidence=source_confidence,
            hold=hold,
        )

        self.last_packet = packet

        self.last_packet_by_limb[
            limb
        ] = packet

        # The rate limiter tracks attempted publication time, including
        # dry-run mode. This preserves the same effective controller
        # cadence whether network transmission is enabled or disabled.

        self.last_send_time[
            limb
        ] = current_time

        self.sequence_id += 1

        if not self.enabled:
            self.disabled_packets += 1

            self.disabled_packets_by_limb[
                limb
            ] += 1

            return False

        payload = json.dumps(
            packet,
            separators=(
                ",",
                ":",
            ),
            allow_nan=False,
        ).encode(
            "utf-8"
        )

        self.socket.sendto(
            payload,
            self.destination,
        )

        self.sent_packets += 1

        self.sent_packets_by_limb[
            limb
        ] += 1

        return True

    # =================================================================
    # Packet construction
    # =================================================================

    def build_packet(
        self,
        limb: str,
        joint_positions: Mapping[str, float],
        source_timestamp: float,
        source_sequence_id: Optional[int],
        source_confidence: float,
        hold: bool,
    ) -> Dict[str, object]:
        """
        Build one robot joint-command packet.
        """

        limb = self._validate_limb(
            limb
        )

        self._validate_joint_positions(
            limb=limb,
            joint_positions=joint_positions,
        )

        source_timestamp = (
            self._validate_timestamp(
                source_timestamp
            )
        )

        source_sequence_id = (
            self._validate_optional_sequence_id(
                source_sequence_id
            )
        )

        source_confidence = (
            self._validate_confidence(
                source_confidence
            )
        )

        if not isinstance(
            hold,
            bool,
        ):
            raise TypeError(
                "hold must be bool."
            )

        expected_names = (
            self.expected_joint_names(
                limb
            )
        )

        ordered_positions = {
            name: float(
                joint_positions[name]
            )
            for name
            in expected_names
        }

        return {
            "schema_version": "0.1",

            "message_type": (
                "robot_joint_command"
            ),

            "sequence_id": (
                self.sequence_id
            ),

            "timestamp": (
                time.time()
            ),

            "source_timestamp": (
                source_timestamp
            ),

            "source_sequence_id": (
                source_sequence_id
            ),

            "limb": limb,

            "control_mode": (
                "position"
            ),

            "hold": (
                hold
            ),

            "joint_positions": (
                ordered_positions
            ),

            "source_confidence": (
                source_confidence
            ),

            "valid": True,
        }

    # =================================================================
    # Joint names
    # =================================================================

    @staticmethod
    def expected_joint_names(
        limb: str,
    ) -> tuple[str, ...]:
        """
        Return Baxter's seven expected joint names for one limb.
        """

        limb = (
            JointCommandPublisher
            ._validate_limb(
                limb
            )
        )

        return (
            f"{limb}_s0",
            f"{limb}_s1",
            f"{limb}_e0",
            f"{limb}_e1",
            f"{limb}_w0",
            f"{limb}_w1",
            f"{limb}_w2",
        )

    # =================================================================
    # Validation
    # =================================================================

    @staticmethod
    def _validate_limb(
        limb: str,
    ) -> str:
        if not isinstance(
            limb,
            str,
        ):
            raise TypeError(
                "limb must be a string."
            )

        normalized = (
            limb
            .strip()
            .lower()
        )

        if normalized not in (
            "left",
            "right",
        ):
            raise ValueError(
                "limb must be 'left' or 'right'."
            )

        return normalized

    @classmethod
    def _validate_joint_positions(
        cls,
        limb: str,
        joint_positions: Mapping[str, float],
    ) -> None:
        if not isinstance(
            joint_positions,
            Mapping,
        ):
            raise TypeError(
                "joint_positions must be a mapping."
            )

        expected_names = (
            cls.expected_joint_names(
                limb
            )
        )

        supplied_names = set(
            joint_positions.keys()
        )

        expected_set = set(
            expected_names
        )

        missing = (
            expected_set
            - supplied_names
        )

        extra = (
            supplied_names
            - expected_set
        )

        if missing:
            raise ValueError(
                "Missing {} joint positions: {}.".format(
                    limb,
                    ", ".join(
                        sorted(missing)
                    ),
                )
            )

        if extra:
            raise ValueError(
                "Unexpected {} joint positions: {}.".format(
                    limb,
                    ", ".join(
                        sorted(extra)
                    ),
                )
            )

        for joint_name in expected_names:
            value = float(
                joint_positions[
                    joint_name
                ]
            )

            if not math.isfinite(
                value
            ):
                raise ValueError(
                    "Non-finite value for joint "
                    "'{}'.".format(
                        joint_name
                    )
                )

    @staticmethod
    def _validate_timestamp(
        value: float,
    ) -> float:
        numeric = float(
            value
        )

        if not math.isfinite(
            numeric
        ):
            raise ValueError(
                "source_timestamp must be finite."
            )

        return numeric

    @staticmethod
    def _validate_optional_sequence_id(
        value: Optional[int],
    ) -> Optional[int]:
        if value is None:
            return None

        if isinstance(
            value,
            bool,
        ):
            raise TypeError(
                "source_sequence_id must be an integer or None."
            )

        numeric = int(
            value
        )

        if numeric < 0:
            raise ValueError(
                "source_sequence_id must be non-negative."
            )

        return numeric

    @staticmethod
    def _validate_confidence(
        value: float,
    ) -> float:
        numeric = float(
            value
        )

        if not math.isfinite(
            numeric
        ):
            raise ValueError(
                "source_confidence must be finite."
            )

        if not (
            0.0
            <= numeric
            <= 1.0
        ):
            raise ValueError(
                "source_confidence must be in [0, 1]."
            )

        return numeric

    # =================================================================
    # Diagnostics
    # =================================================================

    def statistics(
        self,
    ) -> Dict[str, object]:
        return {
            "enabled": (
                self.enabled
            ),

            "destination": (
                self.destination
            ),

            "sent_packets": (
                self.sent_packets
            ),

            "sent_packets_by_limb": dict(
                self.sent_packets_by_limb
            ),

            "rate_limited_packets": (
                self.rate_limited_packets
            ),

            "rate_limited_packets_by_limb": dict(
                self.rate_limited_packets_by_limb
            ),

            "disabled_packets": (
                self.disabled_packets
            ),

            "disabled_packets_by_limb": dict(
                self.disabled_packets_by_limb
            ),

            "sequence_id": (
                self.sequence_id
            ),

            "has_last_packet": (
                self.last_packet is not None
            ),

            "has_last_packet_by_limb": {
                limb: (
                    packet is not None
                )
                for limb, packet
                in self.last_packet_by_limb.items()
            },
        }

    # =================================================================
    # Lifecycle
    # =================================================================

    def close(
        self,
    ) -> None:
        self.socket.close()

    def __enter__(
        self,
    ) -> "JointCommandPublisher":
        return self

    def __exit__(
        self,
        exception_type,
        exception_value,
        traceback,
    ) -> None:
        self.close()