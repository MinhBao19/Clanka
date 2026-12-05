#!/usr/bin/env python

import json
import math
import socket
import time
import uuid

import numpy as np
import rospy
import tf


def _is_finite(value):
    return (
        not math.isnan(value)
        and not math.isinf(value)
    )


class RobotStatePublisher(object):

    def __init__(
        self,
        arms,
        safety_monitor
    ):
        self.arms = dict(
            arms
        )

        self.safety_monitor = safety_monitor

        # =============================================================
        # Controlled limbs
        # =============================================================

        self.controlled_limbs = tuple(
            str(limb).strip().lower()
            for limb in self._required_param(
                "/baxter_body_module/runtime/controlled_limbs"
            )
        )

        # =============================================================
        # Runtime
        # =============================================================

        self.publish_rate_hz = float(
            self._required_param(
                "/baxter_body_module/runtime/state_publish_rate_hz"
            )
        )

        self.enabled = bool(
            self._required_param(
                "/baxter_body_module/robot_state/enabled"
            )
        )

        # =============================================================
        # Packet contents
        # =============================================================

        self.include_joint_positions = bool(
            self._required_param(
                "/baxter_body_module/robot_state/include_joint_positions"
            )
        )

        self.include_semantic_points = bool(
            self._required_param(
                "/baxter_body_module/robot_state/include_semantic_points"
            )
        )

        self.include_endpoint_pose = bool(
            self._required_param(
                "/baxter_body_module/robot_state/include_endpoint_pose"
            )
        )

        self.include_collision_state = bool(
            self._required_param(
                "/baxter_body_module/robot_state/include_collision_state"
            )
        )

        # =============================================================
        # Frames
        # =============================================================

        self.reference_frame = str(
            self._required_param(
                "/baxter_body_module/frames/reference"
            )
        )

        self.shoulder_suffix = str(
            self._required_param(
                "/baxter_body_module/frames/shoulder_suffix"
            )
        )

        self.elbow_suffix = str(
            self._required_param(
                "/baxter_body_module/frames/elbow_suffix"
            )
        )

        self.wrist_suffix = str(
            self._required_param(
                "/baxter_body_module/frames/wrist_suffix"
            )
        )

        self.hand_suffix = str(
            self._required_param(
                "/baxter_body_module/frames/hand_suffix"
            )
        )

        # =============================================================
        # TF
        # =============================================================

        self.tf_lookup_timeout_seconds = float(
            self._required_param(
                "/baxter_body_module/tf/lookup_timeout_seconds"
            )
        )

        self.allow_last_available_transform = bool(
            self._required_param(
                "/baxter_body_module/tf/allow_last_available_transform"
            )
        )

        # =============================================================
        # Logging
        # =============================================================

        self.print_statistics = bool(
            self._required_param(
                "/baxter_body_module/logging/state_statistics"
            )
        )

        self.print_interval_seconds = float(
            self._required_param(
                "/baxter_body_module/logging/print_interval_seconds"
            )
        )

        # =============================================================
        # UDP
        # =============================================================

        self.destinations = (
            self._load_destinations()
        )

        self._socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        # =============================================================
        # TF listener
        # =============================================================

        self._tf_listener = (
            tf.TransformListener()
        )

        # =============================================================
        # Session
        # =============================================================

        self.session_id = str(
            uuid.uuid4()
        )

        # Independent sequence IDs for each arm.
        #
        # This is important because the host receiver tracks the two
        # limbs independently.

        self.sequence_ids = {
            limb: 0
            for limb in self.controlled_limbs
        }

        # =============================================================
        # Statistics
        # =============================================================

        self.packets_built = 0
        self.packets_sent = 0
        self.send_errors = 0
        self.tf_errors = 0
        self.state_errors = 0

        self.packets_built_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self.packets_sent_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self.state_errors_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self._last_statistics_print_time = (
            time.time()
        )

        self._validate_config()

    # =================================================================
    # Runtime
    # =================================================================

    def run(self):
        if not self.enabled:
            rospy.logwarn(
                "Robot-state publisher disabled."
            )
            return

        self.safety_monitor.start()

        rate = rospy.Rate(
            self.publish_rate_hz
        )

        rospy.loginfo(
            "Robot state publisher started | limbs=%s | rate=%.1f Hz",
            ",".join(
                self.controlled_limbs
            ),
            self.publish_rate_hz
        )

        try:
            while not rospy.is_shutdown():
                self.publish_once()

                self._print_statistics_if_due()

                rate.sleep()

        finally:
            self.close()

    def close(self):
        try:
            self._socket.close()

        except socket.error:
            pass

    # =================================================================
    # Publishing
    # =================================================================

    def publish_once(self):
        any_success = False

        for limb in self.controlled_limbs:
            if self._publish_limb(
                limb
            ):
                any_success = True

        return any_success

    def _publish_limb(
        self,
        limb
    ):
        try:
            packet = self.build_packet(
                limb
            )

            payload = json.dumps(
                packet,
                separators=(",", ":"),
                allow_nan=False
            ).encode(
                "utf-8"
            )

        except Exception as error:
            self.state_errors += 1

            self.state_errors_by_limb[
                limb
            ] += 1

            rospy.logwarn(
                "Unable to build %s robot-state packet: %s",
                limb,
                str(error)
            )

            return False

        successful = 0

        for name, destination in self.destinations:
            try:
                self._socket.sendto(
                    payload,
                    destination
                )

                successful += 1

                self.packets_sent += 1

                self.packets_sent_by_limb[
                    limb
                ] += 1

            except socket.error as error:
                self.send_errors += 1

                rospy.logwarn(
                    "%s robot-state send to %s failed: %s",
                    limb,
                    name,
                    str(error)
                )

        return successful > 0

    # =================================================================
    # Packet
    # =================================================================

    def build_packet(
        self,
        limb
    ):
        limb = str(
            limb
        ).strip().lower()

        if limb not in self.arms:
            raise ValueError(
                "Unknown limb '{}'.".format(
                    limb
                )
            )

        sequence_id = (
            self.sequence_ids[
                limb
            ]
        )

        packet = {
            "schema_version": "1.0",

            "message_type": (
                "baxter_robot_state"
            ),

            "session_id": (
                self.session_id
            ),

            "sequence_id": int(
                sequence_id
            ),

            "timestamp": float(
                time.time()
            ),

            "limb": limb,

            "coordinate_system": {
                "frame_id": (
                    self.reference_frame
                ),

                "units": "metres"
            }
        }

        if self.include_joint_positions:
            packet[
                "joint_positions"
            ] = self._joint_positions(
                limb
            )

        if self.include_semantic_points:
            packet[
                "points"
            ] = self._semantic_points(
                limb
            )

        if self.include_endpoint_pose:
            packet[
                "end_effector"
            ] = self._endpoint_pose(
                limb
            )

        if self.include_collision_state:
            packet[
                "collision"
            ] = self._collision_state()

        self.sequence_ids[
            limb
        ] += 1

        self.packets_built += 1

        self.packets_built_by_limb[
            limb
        ] += 1

        return packet

    # =================================================================
    # Joint state
    # =================================================================

    def _joint_positions(
        self,
        limb
    ):
        arm = self.arms[
            limb
        ]

        measured = (
            arm.joint_angles()
        )

        output = {}

        for name in arm.joint_names:
            value = float(
                measured[
                    name
                ]
            )

            if not _is_finite(
                value
            ):
                raise ValueError(
                    "Joint '{}' is not finite.".format(
                        name
                    )
                )

            output[
                name
            ] = value

        return output

    # =================================================================
    # Semantic points
    # =================================================================

    def _semantic_points(
        self,
        limb
    ):
        return {
            "shoulder": (
                self._lookup_position(
                    self._frame_name(
                        limb,
                        self.shoulder_suffix
                    )
                )
            ),

            "elbow": (
                self._lookup_position(
                    self._frame_name(
                        limb,
                        self.elbow_suffix
                    )
                )
            ),

            "wrist": (
                self._lookup_position(
                    self._frame_name(
                        limb,
                        self.wrist_suffix
                    )
                )
            ),

            "hand": (
                self._lookup_position(
                    self._frame_name(
                        limb,
                        self.hand_suffix
                    )
                )
            )
        }

    @staticmethod
    def _frame_name(
        limb,
        suffix
    ):
        return "{}_{}".format(
            limb,
            suffix
        )

    def _lookup_position(
        self,
        target_frame
    ):
        try:
            if self.allow_last_available_transform:
                lookup_time = (
                    rospy.Time(0)
                )

            else:
                lookup_time = (
                    rospy.Time(0)
                )

            self._tf_listener.waitForTransform(
                self.reference_frame,
                target_frame,
                lookup_time,
                rospy.Duration(
                    self.tf_lookup_timeout_seconds
                )
            )

            translation, unused_rotation = (
                self._tf_listener.lookupTransform(
                    self.reference_frame,
                    target_frame,
                    lookup_time
                )
            )

        except (
            tf.LookupException,
            tf.ConnectivityException,
            tf.ExtrapolationException,
            tf.Exception
        ) as error:
            self.tf_errors += 1

            raise RuntimeError(
                "TF lookup failed for {} -> {}: {}".format(
                    self.reference_frame,
                    target_frame,
                    str(error)
                )
            )

        return [
            float(
                translation[0]
            ),

            float(
                translation[1]
            ),

            float(
                translation[2]
            )
        ]

    # =================================================================
    # End effector
    # =================================================================

    def _endpoint_pose(
        self,
        limb
    ):
        arm = self.arms[
            limb
        ]

        pose = (
            arm.endpoint_pose()
        )

        quaternion = np.asarray(
            pose[
                "orientation_quaternion"
            ],
            dtype=np.float64
        )

        norm = np.linalg.norm(
            quaternion
        )

        if (
            not _is_finite(
                float(norm)
            )
            or norm <= 0.0
        ):
            raise ValueError(
                "{} endpoint quaternion is invalid.".format(
                    limb
                )
            )

        quaternion = (
            quaternion
            / norm
        )

        rotation = (
            self._quaternion_to_rotation_matrix(
                quaternion
            )
        )

        return {
            "position": list(
                pose[
                    "position"
                ]
            ),

            "orientation_quaternion": (
                quaternion.tolist()
            ),

            "rotation_matrix": (
                rotation.tolist()
            ),

            "frame_id": (
                self.reference_frame
            )
        }

    @staticmethod
    def _quaternion_to_rotation_matrix(
        quaternion
    ):
        x = float(
            quaternion[0]
        )

        y = float(
            quaternion[1]
        )

        z = float(
            quaternion[2]
        )

        w = float(
            quaternion[3]
        )

        return np.asarray(
            [
                [
                    1.0 - 2.0 * (
                        y * y
                        + z * z
                    ),

                    2.0 * (
                        x * y
                        - z * w
                    ),

                    2.0 * (
                        x * z
                        + y * w
                    )
                ],

                [
                    2.0 * (
                        x * y
                        + z * w
                    ),

                    1.0 - 2.0 * (
                        x * x
                        + z * z
                    ),

                    2.0 * (
                        y * z
                        - x * w
                    )
                ],

                [
                    2.0 * (
                        x * z
                        - y * w
                    ),

                    2.0 * (
                        y * z
                        + x * w
                    ),

                    1.0 - 2.0 * (
                        x * x
                        + y * y
                    )
                ]
            ],
            dtype=np.float64
        )

    # =================================================================
    # Collision
    # =================================================================

    def _collision_state(
        self
    ):
        state = (
            self.safety_monitor.state()
        )

        return {
            "available": bool(
                state[
                    "available"
                ]
            ),

            "self_collision": (
                state[
                    "self_collision"
                ]
            ),

            "environment_collision": (
                state[
                    "environment_collision"
                ]
            ),

            "contacts": (
                state[
                    "contacts"
                ]
            ),

            "minimum_clearance_m": (
                state[
                    "minimum_clearance_m"
                ]
            )
        }

    # =================================================================
    # Destinations
    # =================================================================

    def _load_destinations(
        self
    ):
        output = []

        for destination_name in (
            "controller",
            "evaluation"
        ):
            base = (
                "/baxter_body_module/"
                "robot_state/destinations/"
                + destination_name
            )

            enabled = bool(
                self._required_param(
                    base
                    + "/enabled"
                )
            )

            if not enabled:
                continue

            host = str(
                self._required_param(
                    base
                    + "/host"
                )
            )

            port = int(
                self._required_param(
                    base
                    + "/port"
                )
            )

            output.append(
                (
                    destination_name,
                    (
                        host,
                        port
                    )
                )
            )

        return tuple(
            output
        )

    # =================================================================
    # Logging
    # =================================================================

    def _print_statistics_if_due(
        self
    ):
        if not self.print_statistics:
            return

        now = time.time()

        if (
            now
            - self._last_statistics_print_time
            < self.print_interval_seconds
        ):
            return

        self._last_statistics_print_time = (
            now
        )

        built_parts = []

        sent_parts = []

        for limb in self.controlled_limbs:
            built_parts.append(
                "{}={}".format(
                    limb,
                    self.packets_built_by_limb[
                        limb
                    ]
                )
            )

            sent_parts.append(
                "{}={}".format(
                    limb,
                    self.packets_sent_by_limb[
                        limb
                    ]
                )
            )

        rospy.loginfo(
            "BODY STATE | built=%d (%s) | "
            "sent=%d (%s) | "
            "TFerr=%d | stateerr=%d | senderr=%d",
            self.packets_built,
            ", ".join(
                built_parts
            ),
            self.packets_sent,
            ", ".join(
                sent_parts
            ),
            self.tf_errors,
            self.state_errors,
            self.send_errors
        )

    # =================================================================
    # Validation
    # =================================================================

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

            if limb not in self.arms:
                raise ValueError(
                    "No BaxterArm supplied for limb "
                    "'{}'.".format(
                        limb
                    )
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

        if self.publish_rate_hz <= 0.0:
            raise ValueError(
                "state_publish_rate_hz must be positive."
            )

        if self.tf_lookup_timeout_seconds <= 0.0:
            raise ValueError(
                "tf lookup timeout must be positive."
            )

        if self.print_interval_seconds <= 0.0:
            raise ValueError(
                "print_interval_seconds must be positive."
            )

    # =================================================================
    # ROS parameters
    # =================================================================

    @staticmethod
    def _required_param(
        name
    ):
        if not rospy.has_param(
            name
        ):
            raise KeyError(
                "Missing required ROS parameter: {}".format(
                    name
                )
            )

        return rospy.get_param(
            name
        )