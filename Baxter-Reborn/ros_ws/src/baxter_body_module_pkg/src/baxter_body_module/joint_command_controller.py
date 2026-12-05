#!/usr/bin/env python

import math
import time

import rospy


def _is_finite(value):
    return (
        not math.isnan(value)
        and not math.isinf(value)
    )


class JointCommandController(object):

    def __init__(
        self,
        arms,
        receiver
    ):
        """
        Args:
            arms:
                Mapping:

                    {
                        "left": BaxterArm(...),
                        "right": BaxterArm(...),
                    }

            receiver:
                Shared JointCommandReceiver listening on one UDP port.
        """

        self.arms = dict(
            arms
        )

        self.receiver = receiver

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
        # Control
        # =============================================================

        self.control_enabled = bool(
            self._required_param(
                "/baxter_body_module/control/enabled"
            )
        )

        self.control_mode = str(
            self._required_param(
                "/baxter_body_module/control/mode"
            )
        ).strip().lower()

        self.update_rate_hz = float(
            self._required_param(
                "/baxter_body_module/runtime/command_update_rate_hz"
            )
        )

        # =============================================================
        # Timeout
        # =============================================================

        self.command_timeout_seconds = float(
            self._required_param(
                "/baxter_body_module/joint_command/timeout/"
                "command_timeout_seconds"
            )
        )

        self.timeout_mode = str(
            self._required_param(
                "/baxter_body_module/joint_command/timeout/mode"
            )
        ).strip().lower()

        # =============================================================
        # Logging
        # =============================================================

        self.print_statistics = bool(
            self._required_param(
                "/baxter_body_module/logging/command_statistics"
            )
        )

        self.print_interval_seconds = float(
            self._required_param(
                "/baxter_body_module/logging/print_interval_seconds"
            )
        )

        # =============================================================
        # Per-limb command state
        # =============================================================

        self._last_processed_sequence_ids = {
            limb: None
            for limb in self.controlled_limbs
        }

        self._last_valid_commands = {
            limb: None
            for limb in self.controlled_limbs
        }

        self._last_safe_positions = {
            limb: None
            for limb in self.controlled_limbs
        }

        self._last_command_receive_times = {
            limb: None
            for limb in self.controlled_limbs
        }

        self._timed_out = {
            limb: False
            for limb in self.controlled_limbs
        }

        # =============================================================
        # Statistics
        # =============================================================

        self._last_statistics_print_time = (
            time.time()
        )

        self.loop_iterations = 0

        self.commands_applied = 0

        self.commands_applied_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self.timeout_events = 0

        self.timeout_events_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self.command_errors = 0

        self.command_errors_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self._validate_config()

    # =================================================================
    # Runtime
    # =================================================================

    def run(self):
        self.receiver.start()

        rate = rospy.Rate(
            self.update_rate_hz
        )

        rospy.loginfo(
            "Joint controller started | limbs=%s | "
            "rate=%.1f Hz | enabled=%s",
            ",".join(
                self.controlled_limbs
            ),
            self.update_rate_hz,
            self.control_enabled
        )

        try:
            while not rospy.is_shutdown():
                self.step()

                self._print_statistics_if_due()

                rate.sleep()

        finally:
            self.receiver.close()

    # =================================================================
    # Controller step
    # =================================================================

    def step(self):
        self.loop_iterations += 1

        if not self.control_enabled:
            return

        for limb in self.controlled_limbs:
            self._step_limb(
                limb
            )

    def _step_limb(
        self,
        limb
    ):
        arm = self.arms[
            limb
        ]

        command = self.receiver.latest_command(
            limb
        )

        # -------------------------------------------------------------
        # Detect new command
        # -------------------------------------------------------------

        if command is not None:
            last_valid_command = (
                self._last_valid_commands[
                    limb
                ]
            )

            if (
                last_valid_command is None
                or command.sequence_id
                != last_valid_command.sequence_id
            ):
                self._last_valid_commands[
                    limb
                ] = command

                self._last_command_receive_times[
                    limb
                ] = (
                    command.receive_timestamp
                )

                if self._timed_out[
                    limb
                ]:
                    rospy.loginfo(
                        "%s joint command stream recovered.",
                        limb
                    )

                self._timed_out[
                    limb
                ] = False

        # -------------------------------------------------------------
        # Timeout
        # -------------------------------------------------------------

        if self._command_has_timed_out(
            limb
        ):
            self._handle_timeout(
                limb
            )

            return

        if command is None:
            return

        # -------------------------------------------------------------
        # Already processed
        # -------------------------------------------------------------

        last_processed_sequence_id = (
            self._last_processed_sequence_ids[
                limb
            ]
        )

        if (
            last_processed_sequence_id
            is not None
            and command.sequence_id
            == last_processed_sequence_id
        ):
            return

        # -------------------------------------------------------------
        # Apply command
        # -------------------------------------------------------------

        try:
            # A hold packet explicitly carries the safe hold position.
            # Respect it: the host may have re-clamped the old P3 against
            # newer measured state. BaxterArm applies final joint safety.
            safe_positions = arm.command_positions(command.joint_positions)

            self._last_safe_positions[
                limb
            ] = dict(
                safe_positions
            )

            self._last_processed_sequence_ids[
                limb
            ] = (
                command.sequence_id
            )

            self.commands_applied += 1

            self.commands_applied_by_limb[
                limb
            ] += 1

        except Exception as error:
            self.command_errors += 1

            self.command_errors_by_limb[
                limb
            ] += 1

            rospy.logerr(
                "Failed to apply %s joint command: %s",
                limb,
                str(error)
            )

    # =================================================================
    # Timeout
    # =================================================================

    def _command_has_timed_out(
        self,
        limb
    ):
        receive_time = (
            self._last_command_receive_times[
                limb
            ]
        )

        if receive_time is None:
            return False

        return (
            time.time()
            - receive_time
            > self.command_timeout_seconds
        )

    def _handle_timeout(
        self,
        limb
    ):
        arm = self.arms[
            limb
        ]

        if not self._timed_out[
            limb
        ]:
            self._timed_out[
                limb
            ] = True

            self.timeout_events += 1

            self.timeout_events_by_limb[
                limb
            ] += 1

            rospy.logwarn(
                "%s joint command timeout. Mode='%s'.",
                limb,
                self.timeout_mode
            )

        # -------------------------------------------------------------
        # HOLD
        # -------------------------------------------------------------

        if self.timeout_mode == "hold":
            try:
                previous_safe_positions = (
                    self._last_safe_positions[
                        limb
                    ]
                )

                if previous_safe_positions is not None:
                    arm.command_positions(
                        previous_safe_positions
                    )

                else:
                    arm.hold_current_position()

            except Exception as error:
                self.command_errors += 1

                self.command_errors_by_limb[
                    limb
                ] += 1

                rospy.logerr(
                    "%s timeout hold failed: %s",
                    limb,
                    str(error)
                )

        # -------------------------------------------------------------
        # STOP
        # -------------------------------------------------------------

        elif self.timeout_mode == "stop":
            return

    # =================================================================
    # Statistics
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

        receiver_stats = (
            self.receiver.statistics()
        )

        limb_parts = []

        for limb in self.controlled_limbs:
            limb_parts.append(
                "{}={}".format(
                    limb,
                    self.commands_applied_by_limb[
                        limb
                    ]
                )
            )

        timeout_parts = []

        for limb in self.controlled_limbs:
            timeout_parts.append(
                "{}={}".format(
                    limb,
                    self._timed_out[
                        limb
                    ]
                )
            )

        rospy.loginfo(
            "BODY COMMAND | applied=%d (%s) | "
            "accepted=%d | received=%d | "
            "timeout=(%s) | errors=%d",
            self.commands_applied,
            ", ".join(
                limb_parts
            ),
            receiver_stats[
                "accepted_packets"
            ],
            receiver_stats[
                "received_packets"
            ],
            ", ".join(
                timeout_parts
            ),
            self.command_errors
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
                    "No BaxterArm supplied for controlled "
                    "limb '{}'.".format(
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

        if self.control_mode != "position":
            raise ValueError(
                "JointCommandController currently only "
                "supports position control."
            )

        if self.update_rate_hz <= 0.0:
            raise ValueError(
                "command_update_rate_hz must be positive."
            )

        if self.command_timeout_seconds <= 0.0:
            raise ValueError(
                "command_timeout_seconds must be positive."
            )

        if self.timeout_mode not in (
            "hold",
            "stop"
        ):
            raise ValueError(
                "timeout mode must be 'hold' or 'stop'."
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