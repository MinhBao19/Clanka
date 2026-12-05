#!/usr/bin/env python

import json
import math
import socket
import threading
import time

import rospy

import math

def _is_finite(value):
    return not math.isnan(value) and not math.isinf(value)

class JointCommand(object):

    def __init__(
        self,
        schema_version,
        message_type,
        sequence_id,
        timestamp,
        source_timestamp,
        source_sequence_id,
        limb,
        control_mode,
        hold,
        joint_positions,
        source_confidence,
        valid,
        receive_timestamp,
        raw_packet
    ):
        self.schema_version = schema_version
        self.message_type = message_type
        self.sequence_id = sequence_id
        self.timestamp = timestamp
        self.source_timestamp = source_timestamp
        self.source_sequence_id = source_sequence_id
        self.limb = limb
        self.control_mode = control_mode
        self.hold = hold
        self.joint_positions = joint_positions
        self.source_confidence = source_confidence
        self.valid = valid
        self.receive_timestamp = receive_timestamp
        self.raw_packet = raw_packet

    @property
    def age_seconds(self):
        return max(
            0.0,
            time.time() - self.timestamp
        )

    @property
    def receive_age_seconds(self):
        return max(
            0.0,
            time.time() - self.receive_timestamp
        )


class JointCommandReceiver(object):

    def __init__(self):
        self.controlled_limbs = tuple(
            str(limb).strip().lower()
            for limb in self._required_param(
                "/baxter_body_module/runtime/controlled_limbs"
            )
        )

        self.joint_suffixes = tuple(
            self._required_param(
                "/baxter_body_module/robot/joint_suffixes"
            )
        )

        self.joint_names = {
            limb: tuple(
                "{}_{}".format(limb, suffix)
                for suffix in self.joint_suffixes
            )
            for limb in self.controlled_limbs
        }

        self.bind_host = str(
            self._required_param(
                "/baxter_body_module/joint_command/receiver/bind_host"
            )
        )

        self.bind_port = int(
            self._required_param(
                "/baxter_body_module/joint_command/receiver/bind_port"
            )
        )

        self.socket_timeout_seconds = float(
            self._required_param(
                "/baxter_body_module/joint_command/receiver/socket_timeout_seconds"
            )
        )

        self.maximum_packet_size_bytes = int(
            self._required_param(
                "/baxter_body_module/joint_command/receiver/maximum_packet_size_bytes"
            )
        )

        self.reject_out_of_order = bool(
            self._required_param(
                "/baxter_body_module/joint_command/receiver/reject_out_of_order"
            )
        )

        self.required_message_type = str(
            self._required_param(
                "/baxter_body_module/joint_command/validation/required_message_type"
            )
        )

        self.required_control_mode = str(
            self._required_param(
                "/baxter_body_module/joint_command/validation/required_control_mode"
            )
        )

        self.maximum_command_age_seconds = float(
            self._required_param(
                "/baxter_body_module/joint_command/validation/maximum_command_age_seconds"
            )
        )

        self.require_valid_flag = bool(
            self._required_param(
                "/baxter_body_module/joint_command/validation/require_valid_flag"
            )
        )

        self.print_rejected_commands = bool(
            self._required_param(
                "/baxter_body_module/logging/print_rejected_commands"
            )
        )

        self._validate_config()

        self._socket = None
        self._thread = None

        self._stop_event = threading.Event()
        self._command_available = threading.Event()
        self._lock = threading.RLock()

        self._latest_commands = {
            limb: None
            for limb in self.controlled_limbs
        }

        self._last_sequence_ids = {
            limb: None
            for limb in self.controlled_limbs
        }

        self.received_packets = 0
        self.accepted_packets = 0
        self.rejected_packets = 0
        self.decode_errors = 0
        self.validation_errors = 0
        self.out_of_order_packets = 0
        self.stale_packets = 0

        self.last_error = None
        self.last_source_address = None

    @property
    def is_running(self):
        return (
            self._thread is not None
            and self._thread.is_alive()
        )

    # =================================================================
    # Lifecycle
    # =================================================================

    def start(self):
        with self._lock:
            if self.is_running:
                return

            self._stop_event.clear()
            self._command_available.clear()

            udp_socket = socket.socket(
                socket.AF_INET,
                socket.SOCK_DGRAM
            )

            udp_socket.setsockopt(
                socket.SOL_SOCKET,
                socket.SO_REUSEADDR,
                1
            )

            udp_socket.bind(
                (
                    self.bind_host,
                    self.bind_port
                )
            )

            udp_socket.settimeout(
                self.socket_timeout_seconds
            )

            self._socket = udp_socket

            self._thread = threading.Thread(
                target=self._receive_loop,
                name="joint-command-receiver"
            )

            self._thread.daemon = True
            self._thread.start()

            rospy.loginfo(
                "Joint command receiver listening on %s:%d",
                self.bind_host,
                self.bind_port
            )

    def close(self):
        self._stop_event.set()

        if self._socket is not None:
            try:
                self._socket.close()
            except socket.error:
                pass

        if (
            self._thread is not None
            and self._thread.is_alive()
        ):
            self._thread.join(
                2.0
            )

        self._socket = None
        self._thread = None

    # =================================================================
    # Access
    # =================================================================

    def latest_command(self, limb):
        limb = str(limb).strip().lower()

        with self._lock:
            return self._latest_commands.get(limb)

    def statistics(
        self
    ):
        commands = {
            limb: self.latest_command(
                limb
            )
            for limb in self.controlled_limbs
        }

        return {
            "controlled_limbs": list(
                self.controlled_limbs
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

            "decode_errors": (
                self.decode_errors
            ),

            "validation_errors": (
                self.validation_errors
            ),

            "out_of_order_packets": (
                self.out_of_order_packets
            ),

            "stale_packets": (
                self.stale_packets
            ),

            "last_error": (
                self.last_error
            ),

            "last_source_address": (
                self.last_source_address
            ),

            "last_sequence_ids": {
                limb: (
                    None
                    if commands[
                        limb
                    ] is None
                    else commands[
                        limb
                    ].sequence_id
                )
                for limb in self.controlled_limbs
            },
        }

    # =================================================================
    # Receive loop
    # =================================================================

    def _receive_loop(self):
        while not self._stop_event.is_set():
            try:
                payload, source_address = self._socket.recvfrom(
                    self.maximum_packet_size_bytes
                )

            except socket.timeout:
                continue

            except socket.error:
                if self._stop_event.is_set():
                    break

                continue

            self.received_packets += 1
            self.last_source_address = source_address

            try:
                packet = json.loads(
                    payload.decode("utf-8")
                )

                if not isinstance(packet, dict):
                    raise ValueError(
                        "Packet must be a JSON object."
                    )

                command = self._validate_packet(
                    packet,
                    time.time()
                )

                self._validate_sequence(command)
                self._validate_command_age(command)

            except Exception as error:
                self.rejected_packets += 1
                self.validation_errors += 1
                self.last_error = str(error)

                if self.print_rejected_commands:
                    rospy.logwarn(
                        "Rejected joint command: %s",
                        str(error)
                    )

                continue

            with self._lock:
                self._latest_commands[
                    command.limb
                ] = command

                self._last_sequence_ids[
                    command.limb
                ] = command.sequence_id

                self.accepted_packets += 1
                self.last_error = None
                self._command_available.set()

    # =================================================================
    # Validation
    # =================================================================

    def _validate_packet(
        self,
        packet,
        receive_timestamp
    ):
        schema_version = str(
            packet.get(
                "schema_version",
                ""
            )
        )

        message_type = str(
            packet.get(
                "message_type",
                ""
            )
        )

        if message_type != self.required_message_type:
            raise ValueError(
                "Expected message_type '{}', received '{}'.".format(
                    self.required_message_type,
                    message_type
                )
            )

        sequence_id = int(
            packet["sequence_id"]
        )

        timestamp = float(
            packet["timestamp"]
        )

        source_timestamp = float(
            packet["source_timestamp"]
        )

        source_sequence_id = packet.get(
            "source_sequence_id"
        )

        if source_sequence_id is not None:
            source_sequence_id = int(
                source_sequence_id
            )

        limb = str(
            packet["limb"]
        ).strip().lower()

        if limb not in self.controlled_limbs:
            raise ValueError(
                "Unexpected limb '{}'. Expected one of: {}.".format(
                    limb,
                    ", ".join(
                        self.controlled_limbs
                    )
                )
            )

        control_mode = str(
            packet["control_mode"]
        ).strip().lower()

        if control_mode != self.required_control_mode:
            raise ValueError(
                "Expected control_mode '{}', received '{}'.".format(
                    self.required_control_mode,
                    control_mode
                )
            )

        hold = packet["hold"]
        valid = packet["valid"]

        if not isinstance(
            hold,
            bool
        ):
            raise ValueError(
                "hold must be bool."
            )

        if not isinstance(
            valid,
            bool
        ):
            raise ValueError(
                "valid must be bool."
            )

        if (
            self.require_valid_flag
            and not valid
        ):
            raise ValueError(
                "Command valid flag is false."
            )

        source_confidence = float(
            packet["source_confidence"]
        )

        if not (
            0.0
            <= source_confidence
            <= 1.0
        ):
            raise ValueError(
                "source_confidence must be in [0, 1]."
            )

        joint_positions = self._parse_joint_positions(
            limb,
            packet["joint_positions"]
        )

        return JointCommand(
            schema_version=schema_version,
            message_type=message_type,
            sequence_id=sequence_id,
            timestamp=timestamp,
            source_timestamp=source_timestamp,
            source_sequence_id=source_sequence_id,
            limb=limb,
            control_mode=control_mode,
            hold=hold,
            joint_positions=joint_positions,
            source_confidence=source_confidence,
            valid=valid,
            receive_timestamp=receive_timestamp,
            raw_packet=dict(packet)
        )

    def _parse_joint_positions(
        self,
        limb,
        value
    ):
        if not isinstance(
            value,
            dict
        ):
            raise ValueError(
                "joint_positions must be a mapping."
            )

        expected_joint_names = (
            self.joint_names[
                limb
            ]
        )

        missing = [
            name
            for name in expected_joint_names
            if name not in value
        ]

        if missing:
            raise ValueError(
                "joint_positions is missing joints: {}.".format(
                    ", ".join(
                        missing
                    )
                )
            )

        output = {}

        for name in expected_joint_names:
            converted = float(
                value[
                    name
                ]
            )

            if not _is_finite(
                converted
            ):
                raise ValueError(
                    "joint_positions.{} is not finite.".format(
                        name
                    )
                )

            output[
                name
            ] = converted

        return output

    def _validate_sequence(
        self,
        command
    ):
        if not self.reject_out_of_order:
            return

        previous_sequence_id = (
            self._last_sequence_ids[
                command.limb
            ]
        )

        if previous_sequence_id is None:
            return

        if (
            command.sequence_id
            <= previous_sequence_id
        ):
            self.out_of_order_packets += 1

            raise ValueError(
                "Out-of-order {} command sequence {} <= {}.".format(
                    command.limb,
                    command.sequence_id,
                    previous_sequence_id
                )
            )

    def _validate_command_age(self, command):
        age = command.age_seconds

        if age > self.maximum_command_age_seconds:
            self.stale_packets += 1

            raise ValueError(
                "Command age {:.3f}s exceeds {:.3f}s.".format(
                    age,
                    self.maximum_command_age_seconds
                )
            )

    def _validate_config(
        self
    ):
        if not self.controlled_limbs:
            raise ValueError(
                "controlled_limbs must not be empty."
            )

        for limb in self.controlled_limbs:
            if limb not in (
                "left",
                "right"
            ):
                raise ValueError(
                    "controlled_limbs may only contain "
                    "'left' and 'right'."
                )

        if (
            len(
                set(
                    self.controlled_limbs
                )
            )
            != len(
                self.controlled_limbs
            )
        ):
            raise ValueError(
                "controlled_limbs must not contain duplicates."
            )

        if not (
            1
            <= self.bind_port
            <= 65535
        ):
            raise ValueError(
                "bind_port is invalid."
            )

        if (
            self.socket_timeout_seconds
            <= 0.0
        ):
            raise ValueError(
                "socket_timeout_seconds must be positive."
            )

        if (
            self.maximum_command_age_seconds
            <= 0.0
        ):
            raise ValueError(
                "maximum_command_age_seconds must be positive."
            )

    @staticmethod
    def _required_param(name):
        if not rospy.has_param(name):
            raise KeyError(
                "Missing required ROS parameter: {}".format(
                    name
                )
            )

        return rospy.get_param(name)