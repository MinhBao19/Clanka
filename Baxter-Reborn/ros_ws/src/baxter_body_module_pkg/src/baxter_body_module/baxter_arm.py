#!/usr/bin/env python

import math

import baxter_interface
import rospy


def _is_finite(value):
    return not math.isnan(value) and not math.isinf(value)


class BaxterArm(object):

    def __init__(self, limb):
        # =============================================================
        # Limb
        # =============================================================

        self.controlled_limb = str(
            limb
        ).strip().lower()

        if self.controlled_limb not in (
            "left",
            "right"
        ):
            raise ValueError(
                "limb must be 'left' or 'right'."
            )

        # =============================================================
        # Runtime configuration
        # =============================================================

        self.simulation = bool(
            self._required_param(
                "/baxter_body_module/runtime/simulation"
            )
        )

        self.enable_robot_on_start = bool(
            self._required_param(
                "/baxter_body_module/runtime/enable_robot_on_start"
            )
        )

        self.disable_robot_on_shutdown = bool(
            self._required_param(
                "/baxter_body_module/runtime/disable_robot_on_shutdown"
            )
        )

        # =============================================================
        # Control configuration
        # =============================================================

        self.position_speed = float(
            self._required_param(
                "/baxter_body_module/control/position_speed"
            )
        )

        self.joint_suffixes = tuple(
            self._required_param(
                "/baxter_body_module/robot/joint_suffixes"
            )
        )

        self.clamp_to_joint_limits = bool(
            self._required_param(
                "/baxter_body_module/control/safety/clamp_to_joint_limits"
            )
        )

        self.clamp_to_maximum_step = bool(
            self._required_param(
                "/baxter_body_module/control/safety/clamp_to_maximum_step"
            )
        )

        self.reject_non_finite_commands = bool(
            self._required_param(
                "/baxter_body_module/control/safety/reject_non_finite_commands"
            )
        )

        self.maximum_joint_step = self._load_joint_value_map(
            "/baxter_body_module/control/maximum_joint_step_rad"
        )

        self.joint_limits = self._load_joint_limits(
            "/baxter_body_module/control/joint_limits"
        )

        # =============================================================
        # Joint names
        # =============================================================

        self.joint_names = tuple(
            "{}_{}".format(
                self.controlled_limb,
                suffix
            )
            for suffix in self.joint_suffixes
        )

        self._validate_config()

        # =============================================================
        # Baxter interfaces
        # =============================================================

        rospy.loginfo(
            "Creating Baxter arm interface | limb=%s | simulation=%s",
            self.controlled_limb,
            self.simulation
        )

        self._limb = baxter_interface.Limb(
            self.controlled_limb
        )

        self._robot_enable = baxter_interface.RobotEnable(
            baxter_interface.CHECK_VERSION
        )

        self._initial_robot_enabled = bool(
            self._robot_enable.state().enabled
        )

        if self.enable_robot_on_start:
            self.enable_robot()

        self._limb.set_joint_position_speed(
            self.position_speed
        )

    # =================================================================
    # Lifecycle
    # =================================================================

    def enable_robot(self):
        if self._robot_enable.state().enabled:
            return

        rospy.loginfo(
            "Enabling Baxter."
        )

        self._robot_enable.enable()

    def disable_robot(self):
        if not self._robot_enable.state().enabled:
            return

        rospy.loginfo(
            "Disabling Baxter."
        )

        self._robot_enable.disable()

    def shutdown(self):
        if (
            self.disable_robot_on_shutdown
            and not self._initial_robot_enabled
        ):
            self.disable_robot()

    # =================================================================
    # State
    # =================================================================

    def robot_enabled(self):
        return bool(
            self._robot_enable.state().enabled
        )

    def joint_angles(self):
        measured = self._limb.joint_angles()

        return {
            name: float(
                measured[name]
            )
            for name in self.joint_names
        }

    def joint_angle_vector(self):
        measured = self.joint_angles()

        return tuple(
            measured[name]
            for name in self.joint_names
        )

    def joint_velocities(self):
        measured = self._limb.joint_velocities()

        return {
            name: float(
                measured[name]
            )
            for name in self.joint_names
        }

    def joint_efforts(self):
        measured = self._limb.joint_efforts()

        return {
            name: float(
                measured[name]
            )
            for name in self.joint_names
        }

    def endpoint_pose(self):
        pose = self._limb.endpoint_pose()

        position = pose[
            "position"
        ]

        orientation = pose[
            "orientation"
        ]

        return {
            "position": [
                float(position.x),
                float(position.y),
                float(position.z)
            ],
            "orientation_quaternion": [
                float(orientation.x),
                float(orientation.y),
                float(orientation.z),
                float(orientation.w)
            ]
        }

    # =================================================================
    # Commands
    # =================================================================

    def command_positions(
        self,
        requested_positions
    ):
        requested = self._validate_command_mapping(
            requested_positions
        )

        current = self.joint_angles()

        safe_command = {}

        for joint_name in self.joint_names:
            suffix = self._joint_suffix(
                joint_name
            )

            target = requested[
                joint_name
            ]

            current_value = current[
                joint_name
            ]

            # ---------------------------------------------------------
            # Joint-limit clamp
            # ---------------------------------------------------------

            if self.clamp_to_joint_limits:
                lower, upper = self.joint_limits[
                    suffix
                ]

                target = min(
                    max(
                        target,
                        lower
                    ),
                    upper
                )

            # ---------------------------------------------------------
            # Maximum-step clamp
            # ---------------------------------------------------------

            if self.clamp_to_maximum_step:
                maximum_step = self.maximum_joint_step[
                    suffix
                ]

                difference = (
                    target
                    - current_value
                )

                difference = min(
                    max(
                        difference,
                        -maximum_step
                    ),
                    maximum_step
                )

                target = (
                    current_value
                    + difference
                )

            safe_command[
                joint_name
            ] = float(
                target
            )

        self._limb.set_joint_positions(
            safe_command
        )

        return safe_command

    def hold_current_position(self):
        current = self.joint_angles()

        self._limb.set_joint_positions(
            current
        )

        return current

    # =================================================================
    # Validation
    # =================================================================

    def _validate_command_mapping(
        self,
        values
    ):
        if not isinstance(
            values,
            dict
        ):
            raise TypeError(
                "Joint command must be a dictionary."
            )

        missing = [
            name
            for name in self.joint_names
            if name not in values
        ]

        if missing:
            raise ValueError(
                "Joint command is missing joints: {}.".format(
                    ", ".join(
                        missing
                    )
                )
            )

        unexpected = [
            name
            for name in values
            if name not in self.joint_names
        ]

        if unexpected:
            raise ValueError(
                "Joint command contains unexpected joints: {}.".format(
                    ", ".join(
                        unexpected
                    )
                )
            )

        converted = {}

        for name in self.joint_names:
            value = float(
                values[name]
            )

            if (
                self.reject_non_finite_commands
                and not _is_finite(
                    value
                )
            ):
                raise ValueError(
                    "Joint '{}' contains a non-finite value.".format(
                        name
                    )
                )

            converted[
                name
            ] = value

        return converted

    # =================================================================
    # Config loading
    # =================================================================

    def _load_joint_value_map(
        self,
        parameter_path
    ):
        values = self._required_param(
            parameter_path
        )

        if not isinstance(
            values,
            dict
        ):
            raise ValueError(
                "{} must be a mapping.".format(
                    parameter_path
                )
            )

        output = {}

        for suffix in self.joint_suffixes:
            if suffix not in values:
                raise ValueError(
                    "{} is missing '{}'.".format(
                        parameter_path,
                        suffix
                    )
                )

            value = float(
                values[
                    suffix
                ]
            )

            if not _is_finite(
                value
            ):
                raise ValueError(
                    "{}.{} must be finite.".format(
                        parameter_path,
                        suffix
                    )
                )

            output[
                suffix
            ] = value

        return output

    def _load_joint_limits(
        self,
        parameter_path
    ):
        values = self._required_param(
            parameter_path
        )

        if not isinstance(
            values,
            dict
        ):
            raise ValueError(
                "{} must be a mapping.".format(
                    parameter_path
                )
            )

        output = {}

        for suffix in self.joint_suffixes:
            if suffix not in values:
                raise ValueError(
                    "{} is missing '{}'.".format(
                        parameter_path,
                        suffix
                    )
                )

            joint_config = values[
                suffix
            ]

            if not isinstance(
                joint_config,
                dict
            ):
                raise ValueError(
                    "{}.{} must be a mapping.".format(
                        parameter_path,
                        suffix
                    )
                )

            if (
                "minimum" not in joint_config
                or "maximum" not in joint_config
            ):
                raise ValueError(
                    "{}.{} must contain minimum and maximum.".format(
                        parameter_path,
                        suffix
                    )
                )

            minimum = float(
                joint_config[
                    "minimum"
                ]
            )

            maximum = float(
                joint_config[
                    "maximum"
                ]
            )

            if (
                not _is_finite(
                    minimum
                )
                or not _is_finite(
                    maximum
                )
            ):
                raise ValueError(
                    "{}.{} limits must be finite.".format(
                        parameter_path,
                        suffix
                    )
                )

            if minimum >= maximum:
                raise ValueError(
                    "{}.{} minimum must be less than maximum.".format(
                        parameter_path,
                        suffix
                    )
                )

            output[
                suffix
            ] = (
                minimum,
                maximum
            )

        return output

    def _validate_config(self):
        if self.controlled_limb not in (
            "left",
            "right"
        ):
            raise ValueError(
                "limb must be 'left' or 'right'."
            )

        if not self.joint_suffixes:
            raise ValueError(
                "robot.joint_suffixes must not be empty."
            )

        if not (
            0.0
            < self.position_speed
            <= 1.0
        ):
            raise ValueError(
                "control.position_speed must be in (0, 1]."
            )

        for suffix in self.joint_suffixes:
            if (
                self.maximum_joint_step[
                    suffix
                ]
                <= 0.0
            ):
                raise ValueError(
                    "Maximum joint step for '{}' must be positive.".format(
                        suffix
                    )
                )

    # =================================================================
    # Helpers
    # =================================================================

    def _joint_suffix(
        self,
        joint_name
    ):
        prefix = (
            self.controlled_limb
            + "_"
        )

        if not joint_name.startswith(
            prefix
        ):
            raise ValueError(
                "Joint '{}' does not belong to '{}' arm.".format(
                    joint_name,
                    self.controlled_limb
                )
            )

        return joint_name[
            len(prefix):
        ]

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