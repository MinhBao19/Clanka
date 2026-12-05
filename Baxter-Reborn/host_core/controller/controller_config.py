from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import yaml


FloatArray = np.ndarray


# =====================================================================
# Data structures
# =====================================================================

@dataclass(frozen=True)
class RuntimeConfig:
    controlled_limbs: tuple[str, ...]
    update_rate_hz: float
    dry_run: bool
    robot_state_enabled: bool
    reset_calibration_on_start: bool
    maximum_pose_age_seconds: float
    perception_dropout_grace_seconds: float
    maximum_future_timestamp_seconds: float
    reject_out_of_order_packets: bool
    publish_fallback_commands: bool
    publish_repeated_hold_commands: bool


@dataclass(frozen=True)
class HandOrientationCalibrationConfig:
    # Apply the fixed rotation in either the world/canonical frame
    # (pre-multiplication) or the hand-local frame (post-multiplication).
    mode: str


@dataclass(frozen=True)
class HumanArmPreprocessorConfig:
    enabled: bool
    robot_arm_length_metres: float
    minimum_segment_length_metres: float
    minimum_confidence: float
    scale_mode: str
    smoothing_alpha: float


@dataclass(frozen=True)
class JointLimitConfig:
    minimum: float
    maximum: float


@dataclass(frozen=True)
class DHParameterConfig:
    a: float
    alpha: float
    d: float
    theta_offset: float


@dataclass(frozen=True)
class LimbProfileConfig:
    validated: bool
    base_transform: FloatArray
    initial_joint_values: FloatArray


@dataclass(frozen=True)
class RobotModelConfig:
    model_type: str
    number_of_joints: int
    joint_suffixes: Tuple[str, ...]
    joint_limits: Dict[str, JointLimitConfig]
    dh_parameters: Tuple[DHParameterConfig, ...]
    reduced_skeleton_indices: Dict[str, int]
    limb_profiles: Dict[str, LimbProfileConfig]
    calibration_rotation: FloatArray
    calibration_translation: FloatArray


@dataclass(frozen=True)
class RetargetingCostWeightsConfig:
    skeleton: float
    landmark: float
    direction: float
    orientation: float
    motion: float
    joint_centre: float
    velocity: float


@dataclass(frozen=True)
class RetargetingCostConfig:
    weights: RetargetingCostWeightsConfig
    maximum_joint_step: FloatArray
    normalize_motion_by_joint_range: bool
    normalize_velocity_by_joint_range: bool
    robot_skeleton_mode: str


@dataclass(frozen=True)
class OptimizerConfig:
    method: str
    maximum_iterations: int
    maximum_function_evaluations: int
    function_tolerance: float
    gradient_tolerance: float
    finite_difference_step: float
    maximum_runtime_seconds: float
    require_optimizer_success: bool
    require_cost_improvement: bool
    cost_improvement_tolerance: float
    options: Dict[str, Any]


@dataclass(frozen=True)
class AcceptanceConfig:
    maximum_cost: float
    maximum_skeleton_error: float
    maximum_output_joint_step: FloatArray
    apply_step_check_to_first_frame: bool


@dataclass(frozen=True)
class FallbackConfig:
    mode: str
    reset_after_consecutive_failures: int


@dataclass(frozen=True)
class StallWatchdogConfig:
    enabled: bool
    duration_seconds: float
    minimum_target_error_rad: float
    minimum_command_error_rad: float
    maximum_progress_rad: float
    maximum_observation_gap_seconds: float


@dataclass(frozen=True)
class RobotStateControlConfig:
    require_robot_state: bool
    initialize_optimizer_from_robot_state: bool
    continuously_sync_optimizer_state: bool
    maximum_measured_joint_step: FloatArray
    clamp_commands_to_measured_state: bool
    # Optional for compatibility with historical experiment YAML snapshots.
    stall_watchdog: StallWatchdogConfig | None = None


@dataclass(frozen=True)
class ModelCalibrationConfig:
    enabled: bool
    require_before_publish: bool
    collect_automatically: bool
    estimate_automatically: bool
    mode: str
    minimum_samples: int
    maximum_samples: int
    minimum_point_count: int
    use_hand_point: bool
    shoulder_relative: bool
    estimate_translation: bool
    maximum_rms_error_metres: float
    maximum_point_error_metres: float
    maximum_condition_number: float
    require_motion_between_samples: bool
    minimum_motion_metres: float
    reject_reflection: bool
    yaw_sign: float


@dataclass(frozen=True)
class RecordingConfig:
    enabled: bool
    path: str
    flush_every_n_records: int


@dataclass(frozen=True)
class DiagnosticsConfig:
    enabled: bool
    print_enabled: bool
    print_every_n_frames: int
    runtime_warning_seconds: float
    skeleton_error_warning: float
    runtime_state_print_interval_seconds: float
    recording: RecordingConfig


@dataclass(frozen=True)
class SchedulingConfig:
    robot_state_update_interval_seconds: float
    idle_sleep_seconds: float
    asynchronous_ocra: bool


@dataclass(frozen=True)
class PosePublisherNetworkConfig:
    destination_host: str
    destination_port: int
    max_fps: float


@dataclass(frozen=True)
class PoseReceiverNetworkConfig:
    bind_host: str
    bind_port: int
    socket_timeout_seconds: float
    maximum_packet_size_bytes: int


@dataclass(frozen=True)
class JointCommandPublisherNetworkConfig:
    destination_host: str
    destination_port: int
    max_fps: float


@dataclass(frozen=True)
class RobotStateReceiverNetworkConfig:
    bind_host: str
    bind_port: int
    socket_timeout_seconds: float
    state_timeout_seconds: float
    maximum_packet_size_bytes: int
    reject_out_of_order: bool
    require_semantic_points: bool
    require_endpoint_pose: bool


@dataclass(frozen=True)
class RobotStatePublisherNetworkConfig:
    destination_host: str
    controller_destination_port: int
    publish_rate_hz: float
    include_semantic_points: bool
    include_endpoint_pose: bool


@dataclass(frozen=True)
class EvaluationNetworkConfig:
    enabled: bool
    destination_host: str
    destination_port: int


@dataclass(frozen=True)
class FrameConfig:
    reference: str
    shoulder_suffix: str
    elbow_suffix: str
    wrist_suffix: str
    hand_suffix: str


@dataclass(frozen=True)
class ControllerNetworkConfig:
    pose_publisher: PosePublisherNetworkConfig
    pose_receiver: PoseReceiverNetworkConfig
    joint_command_publisher: JointCommandPublisherNetworkConfig
    robot_state_receiver: RobotStateReceiverNetworkConfig
    robot_state_publisher: RobotStatePublisherNetworkConfig
    evaluation: EvaluationNetworkConfig
    frames: FrameConfig


@dataclass(frozen=True)
class ControllerConfig:
    schema_version: str
    config_path: Path
    network_config_path: Path
    runtime: RuntimeConfig
    human_arm_preprocessor: HumanArmPreprocessorConfig
    hand_orientation_calibration: Dict[str, HandOrientationCalibrationConfig]
    robot_model: RobotModelConfig
    retargeting_cost: RetargetingCostConfig
    optimizer: OptimizerConfig
    acceptance: AcceptanceConfig
    fallback: FallbackConfig
    robot_state_control: RobotStateControlConfig
    model_calibration: ModelCalibrationConfig
    diagnostics: DiagnosticsConfig
    scheduling: SchedulingConfig
    network: ControllerNetworkConfig

    @property
    def controlled_limbs(self) -> tuple[str, ...]:
        return self.runtime.controlled_limbs

    def limb_profile(self, limb: str) -> LimbProfileConfig:
        limb = self._validate_enabled_limb(limb)
        return self.robot_model.limb_profiles[limb]

    def joint_names(self, limb: str) -> tuple[str, ...]:
        limb = self._validate_enabled_limb(limb)

        return tuple(
            "{}_{}".format(limb, suffix)
            for suffix in self.robot_model.joint_suffixes
        )

    def frame_name(self, limb: str, semantic_name: str) -> str:
        limb = self._validate_enabled_limb(limb)

        if semantic_name == "reference":
            return self.network.frames.reference

        suffixes = {
            "shoulder": self.network.frames.shoulder_suffix,
            "elbow": self.network.frames.elbow_suffix,
            "wrist": self.network.frames.wrist_suffix,
            "hand": self.network.frames.hand_suffix,
        }

        if semantic_name not in suffixes:
            raise KeyError(
                "Unsupported semantic frame name: {}".format(
                    semantic_name
                )
            )

        return "{}_{}".format(
            limb,
            suffixes[semantic_name],
        )

    def _validate_enabled_limb(self, limb: str) -> str:
        limb = str(limb).strip().lower()

        if limb not in self.controlled_limbs:
            raise ValueError(
                "Limb '{}' is not enabled. Enabled limbs: {}.".format(
                    limb,
                    ", ".join(self.controlled_limbs),
                )
            )

        return limb


# =====================================================================
# Public loader
# =====================================================================

def load_controller_config(config_path: str | Path) -> ControllerConfig:
    controller_path = _resolve_path(config_path)
    root = _load_yaml(controller_path)

    schema_version = _require_string(root, "schema_version")
    configs = _require_mapping(root, "configs")

    network_path_value = _require_string(configs, "controller_network")
    network_path = _resolve_relative_path(
        network_path_value,
        controller_path.parent.parent,
    )

    runtime = _parse_runtime(
        _require_mapping(root, "runtime")
    )

    human_arm_preprocessor = _parse_human_arm_preprocessor(
        _require_mapping(root, "human_arm_preprocessor")
    )

    hand_orientation_calibration = _parse_hand_orientation_calibration(
        _require_mapping(root, "hand_orientation_calibration")
    )

    robot_model = _parse_robot_model(
        _require_mapping(root, "robot_model")
    )

    retargeting_cost = _parse_retargeting_cost(
        _require_mapping(root, "retargeting_cost"),
        robot_model.number_of_joints,
    )

    optimizer = _parse_optimizer(
        _require_mapping(root, "optimizer")
    )

    acceptance = _parse_acceptance(
        _require_mapping(root, "acceptance"),
        robot_model.number_of_joints,
    )

    fallback = _parse_fallback(
        _require_mapping(root, "fallback")
    )

    robot_state_control = _parse_robot_state_control(
        _require_mapping(root, "robot_state_control"),
        robot_model.number_of_joints,
    )

    model_calibration = _parse_model_calibration(
        _require_mapping(root, "model_calibration")
    )

    diagnostics = _parse_diagnostics(
        _require_mapping(root, "diagnostics")
    )

    scheduling = _parse_scheduling(
        _require_mapping(root, "scheduling")
    )

    network = _parse_network_config(
        network_path
    )

    config = ControllerConfig(
        schema_version=schema_version,
        config_path=controller_path,
        network_config_path=network_path,
        runtime=runtime,
        human_arm_preprocessor=human_arm_preprocessor,
        hand_orientation_calibration=hand_orientation_calibration,
        robot_model=robot_model,
        retargeting_cost=retargeting_cost,
        optimizer=optimizer,
        acceptance=acceptance,
        fallback=fallback,
        robot_state_control=robot_state_control,
        model_calibration=model_calibration,
        diagnostics=diagnostics,
        scheduling=scheduling,
        network=network,
    )

    _validate_cross_configuration(config)

    return config


# =====================================================================
# Controller parsing
# =====================================================================


def _parse_hand_orientation_calibration(
    section: Mapping[str, Any],
) -> Dict[str, HandOrientationCalibrationConfig]:
    """Strict per-limb calibration: no hidden right-arm source-code offset.

    Modes:
      none:         unchanged hand rotation
      world_z_180:  180 degrees about canonical/world Z, applied on left
      local_x_180:  180 degrees about hand-forward X, applied on right
      local_z_180:  180 degrees about hand-local Z, applied on right

    The distinction is essential: left and right multiplication are not
    interchangeable for an arbitrary wrist pose.
    """
    allowed = {"none", "world_z_180", "local_x_180", "local_z_180"}
    result = {}
    for limb in ("left", "right"):
        limb_section = _require_mapping(section, limb)
        mode = _require_string(limb_section, "mode").strip().lower()
        if mode not in allowed:
            raise ValueError(
                "hand_orientation_calibration.{}.mode must be one of: {}".format(
                    limb, ", ".join(sorted(allowed))
                )
            )
        result[limb] = HandOrientationCalibrationConfig(mode=mode)
    return result



def _parse_controlled_limbs(section: Mapping[str, Any]) -> tuple[str, ...]:
    values = _require_list(
        section,
        "controlled_limbs",
    )

    if not values:
        raise ValueError(
            "runtime.controlled_limbs must contain at least one limb."
        )

    limbs = tuple(
        str(value).strip().lower()
        for value in values
    )

    allowed_limbs = {
        "left",
        "right",
    }

    invalid_limbs = [
        limb
        for limb in limbs
        if limb not in allowed_limbs
    ]

    if invalid_limbs:
        raise ValueError(
            "runtime.controlled_limbs contains invalid limbs: {}. "
            "Supported limbs are: left, right.".format(
                ", ".join(invalid_limbs)
            )
        )

    if len(set(limbs)) != len(limbs):
        raise ValueError(
            "runtime.controlled_limbs must not contain duplicates."
        )

    return limbs


def _parse_runtime(section: Mapping[str, Any]) -> RuntimeConfig:
    return RuntimeConfig(
        controlled_limbs=_parse_controlled_limbs(section),
        update_rate_hz=_require_positive_float(
            section,
            "update_rate_hz",
        ),
        dry_run=_require_bool(
            section,
            "dry_run",
        ),
        robot_state_enabled=_require_bool(
            section,
            "robot_state_enabled",
        ),
        reset_calibration_on_start=_require_bool(
            section,
            "reset_calibration_on_start",
        ),
        maximum_pose_age_seconds=_require_positive_float(
            section,
            "maximum_pose_age_seconds",
        ),
        perception_dropout_grace_seconds=_require_non_negative_float(
            section, "perception_dropout_grace_seconds",
        ),
        maximum_future_timestamp_seconds=_require_non_negative_float(
            section,
            "maximum_future_timestamp_seconds",
        ),
        reject_out_of_order_packets=_require_bool(
            section,
            "reject_out_of_order_packets",
        ),
        publish_fallback_commands=_require_bool(
            section,
            "publish_fallback_commands",
        ),
        publish_repeated_hold_commands=_require_bool(
            section,
            "publish_repeated_hold_commands",
        ),
    )


def _parse_human_arm_preprocessor(
    section: Mapping[str, Any],
) -> HumanArmPreprocessorConfig:
    scale_mode = _require_string(
        section,
        "scale_mode",
    )

    if scale_mode not in {
        "total_length",
        "none",
    }:
        raise ValueError(
            "human_arm_preprocessor.scale_mode must be "
            "'total_length' or 'none'."
        )

    minimum_confidence = _require_float(
        section,
        "minimum_confidence",
    )

    smoothing_alpha = _require_float(
        section,
        "smoothing_alpha",
    )

    if not 0.0 <= minimum_confidence <= 1.0:
        raise ValueError(
            "human_arm_preprocessor.minimum_confidence "
            "must be in [0, 1]."
        )

    if not 0.0 < smoothing_alpha <= 1.0:
        raise ValueError(
            "human_arm_preprocessor.smoothing_alpha "
            "must be in (0, 1]."
        )

    return HumanArmPreprocessorConfig(
        enabled=_require_bool(
            section,
            "enabled",
        ),
        robot_arm_length_metres=_require_positive_float(
            section,
            "robot_arm_length_metres",
        ),
        minimum_segment_length_metres=_require_positive_float(
            section,
            "minimum_segment_length_metres",
        ),
        minimum_confidence=minimum_confidence,
        scale_mode=scale_mode,
        smoothing_alpha=smoothing_alpha,
    )


def _parse_robot_model(
    section: Mapping[str, Any],
) -> RobotModelConfig:
    model_type = _require_string(
        section,
        "type",
    )

    number_of_joints = _require_positive_int(
        section,
        "number_of_joints",
    )

    suffix_values = _require_list(
        section,
        "joint_suffixes",
    )

    if len(suffix_values) != number_of_joints:
        raise ValueError(
            "robot_model.joint_suffixes must contain "
            "{} entries.".format(number_of_joints)
        )

    joint_suffixes = tuple(
        str(value)
        for value in suffix_values
    )

    if len(set(joint_suffixes)) != len(joint_suffixes):
        raise ValueError(
            "robot_model.joint_suffixes must be unique."
        )

    joint_limits_section = _require_mapping(
        section,
        "joint_limits",
    )

    joint_limits: Dict[str, JointLimitConfig] = {}

    for suffix in joint_suffixes:
        limit_section = _require_mapping(
            joint_limits_section,
            suffix,
        )

        minimum = _require_float(
            limit_section,
            "minimum",
        )

        maximum = _require_float(
            limit_section,
            "maximum",
        )

        if minimum >= maximum:
            raise ValueError(
                "robot_model.joint_limits.{}.minimum "
                "must be less than maximum.".format(
                    suffix
                )
            )

        joint_limits[suffix] = JointLimitConfig(
            minimum=minimum,
            maximum=maximum,
        )

    dh_values = _require_list(
        section,
        "dh_parameters",
    )

    if len(dh_values) != number_of_joints:
        raise ValueError(
            "robot_model.dh_parameters must contain "
            "{} entries.".format(number_of_joints)
        )

    dh_parameters = []

    for index, raw in enumerate(dh_values):
        if not isinstance(raw, Mapping):
            raise ValueError(
                "robot_model.dh_parameters[{}] must be a mapping."
                .format(index)
            )

        dh_parameters.append(
            DHParameterConfig(
                a=_require_float(
                    raw,
                    "a",
                ),
                alpha=_require_float(
                    raw,
                    "alpha",
                ),
                d=_require_float(
                    raw,
                    "d",
                ),
                theta_offset=_require_float(
                    raw,
                    "theta_offset",
                ),
            )
        )

    skeleton_section = _require_mapping(
        section,
        "reduced_skeleton_indices",
    )

    reduced_skeleton_indices = {
        "shoulder": _require_non_negative_int(
            skeleton_section,
            "shoulder",
        ),
        "elbow": _require_non_negative_int(
            skeleton_section,
            "elbow",
        ),
        "wrist": _require_non_negative_int(
            skeleton_section,
            "wrist",
        ),
        "hand": _require_non_negative_int(
            skeleton_section,
            "hand",
        ),
    }

    limb_profiles_section = _require_mapping(
        section,
        "limb_profiles",
    )

    limb_profiles: Dict[str, LimbProfileConfig] = {}

    for limb in (
        "left",
        "right",
    ):
        profile = _require_mapping(
            limb_profiles_section,
            limb,
        )

        limb_profiles[limb] = LimbProfileConfig(
            validated=_require_bool(
                profile,
                "validated",
            ),
            base_transform=_require_array(
                profile,
                "base_transform",
                (4, 4),
            ),
            initial_joint_values=_require_array(
                profile,
                "initial_joint_values",
                (number_of_joints,),
            ),
        )

    calibration_rotation = _require_array(
        section,
        "calibration_rotation",
        (3, 3),
    )

    calibration_translation = _require_array(
        section,
        "calibration_translation",
        (3,),
    )

    _validate_rotation_matrix(
        calibration_rotation,
        "robot_model.calibration_rotation",
    )

    for limb, profile in limb_profiles.items():
        _validate_homogeneous_transform(
            profile.base_transform,
            "robot_model.limb_profiles.{}.base_transform".format(
                limb
            ),
        )

    return RobotModelConfig(
        model_type=model_type,
        number_of_joints=number_of_joints,
        joint_suffixes=joint_suffixes,
        joint_limits=joint_limits,
        dh_parameters=tuple(dh_parameters),
        reduced_skeleton_indices=reduced_skeleton_indices,
        limb_profiles=limb_profiles,
        calibration_rotation=calibration_rotation,
        calibration_translation=calibration_translation,
    )


def _parse_retargeting_cost(
    section: Mapping[str, Any],
    number_of_joints: int,
) -> RetargetingCostConfig:
    # Reject partially migrated YAML rather than silently ignoring it.
    if "soft_joint_step_threshold_rad" in section:
        raise ValueError(
            "Unsupported retargeting_cost.soft_joint_step_threshold_rad; "
            "use maximum_joint_step until the schema migration is complete."
        )
    weights_section = _require_mapping(
        section,
        "weights",
    )

    weights = RetargetingCostWeightsConfig(
        skeleton=_require_non_negative_float(
            weights_section,
            "skeleton",
        ),
        landmark=_require_non_negative_float(
            weights_section,
            "landmark",
        ),
        direction=_require_non_negative_float(
            weights_section,
            "direction",
        ),
        orientation=_require_non_negative_float(
            weights_section,
            "orientation",
        ),
        motion=_require_non_negative_float(
            weights_section,
            "motion",
        ),
        joint_centre=_require_non_negative_float(
            weights_section,
            "joint_centre",
        ),
        velocity=_require_non_negative_float(
            weights_section,
            "velocity",
        ),
    )

    if sum(weights.__dict__.values()) <= 0.0:
        raise ValueError(
            "At least one retargeting cost weight "
            "must be greater than zero."
        )

    skeleton_mode = _require_string(
        section,
        "robot_skeleton_mode",
    )

    if skeleton_mode not in {
        "reduced",
        "full",
    }:
        raise ValueError(
            "retargeting_cost.robot_skeleton_mode "
            "must be 'reduced' or 'full'."
        )

    return RetargetingCostConfig(
        weights=weights,
        maximum_joint_step=_require_positive_vector(
            section,
            "maximum_joint_step",
            number_of_joints,
        ),
        normalize_motion_by_joint_range=_require_bool(
            section,
            "normalize_motion_by_joint_range",
        ),
        normalize_velocity_by_joint_range=_require_bool(
            section,
            "normalize_velocity_by_joint_range",
        ),
        robot_skeleton_mode=skeleton_mode,
    )


def _parse_optimizer(
    section: Mapping[str, Any],
) -> OptimizerConfig:
    options = _require_mapping(
        section,
        "options",
    )

    return OptimizerConfig(
        method=_require_string(
            section,
            "method",
        ),
        maximum_iterations=_require_positive_int(
            section,
            "maximum_iterations",
        ),
        maximum_function_evaluations=_require_positive_int(
            section,
            "maximum_function_evaluations",
        ),
        function_tolerance=_require_positive_float(
            section,
            "function_tolerance",
        ),
        gradient_tolerance=_require_positive_float(
            section,
            "gradient_tolerance",
        ),
        finite_difference_step=_require_positive_float(
            section,
            "finite_difference_step",
        ),
        maximum_runtime_seconds=_require_positive_float(
            section,
            "maximum_runtime_seconds",
        ),
        require_optimizer_success=_require_bool(
            section,
            "require_optimizer_success",
        ),
        require_cost_improvement=_require_bool(
            section,
            "require_cost_improvement",
        ),
        cost_improvement_tolerance=_require_non_negative_float(
            section,
            "cost_improvement_tolerance",
        ),
        options=dict(options),
    )


def _parse_acceptance(
    section: Mapping[str, Any],
    number_of_joints: int,
) -> AcceptanceConfig:
    return AcceptanceConfig(
        maximum_cost=_require_positive_float(
            section,
            "maximum_cost",
        ),
        maximum_skeleton_error=_require_positive_float(
            section,
            "maximum_skeleton_error",
        ),
        maximum_output_joint_step=_require_positive_vector(
            section,
            "maximum_output_joint_step",
            number_of_joints,
        ),
        apply_step_check_to_first_frame=_require_bool(
            section,
            "apply_step_check_to_first_frame",
        ),
    )


def _parse_fallback(
    section: Mapping[str, Any],
) -> FallbackConfig:
    mode = _require_string(
        section,
        "mode",
    )

    if mode not in {
        "previous",
        "initial",
    }:
        raise ValueError(
            "fallback.mode must be 'previous' or 'initial'."
        )

    return FallbackConfig(
        mode=mode,
        reset_after_consecutive_failures=_require_non_negative_int(
            section,
            "reset_after_consecutive_failures",
        ),
    )


def _parse_robot_state_control(
    section: Mapping[str, Any],
    number_of_joints: int,
) -> RobotStateControlConfig:
    # Historical experiment config snapshots predate this optional guard.
    # Do not reinterpret those old experiments as having had a watchdog.
    stall_section = section.get("stall_watchdog")
    stall_watchdog = None
    if stall_section is not None:
        if not isinstance(stall_section, Mapping):
            raise ValueError("robot_state_control.stall_watchdog must be a mapping")
        stall_watchdog = StallWatchdogConfig(
            enabled=_require_bool(stall_section, "enabled"),
            duration_seconds=_require_positive_float(stall_section, "duration_seconds"),
            minimum_target_error_rad=_require_positive_float(stall_section, "minimum_target_error_rad"),
            minimum_command_error_rad=_require_positive_float(stall_section, "minimum_command_error_rad"),
            maximum_progress_rad=_require_positive_float(stall_section, "maximum_progress_rad"),
            maximum_observation_gap_seconds=_require_positive_float(stall_section, "maximum_observation_gap_seconds"),
        )
    return RobotStateControlConfig(
        stall_watchdog=stall_watchdog,
        require_robot_state=_require_bool(
            section,
            "require_robot_state",
        ),
        initialize_optimizer_from_robot_state=_require_bool(
            section,
            "initialize_optimizer_from_robot_state",
        ),
        continuously_sync_optimizer_state=_require_bool(
            section,
            "continuously_sync_optimizer_state",
        ),
        maximum_measured_joint_step=_require_positive_vector(
            section,
            "maximum_measured_joint_step",
            number_of_joints,
        ),
        clamp_commands_to_measured_state=_require_bool(
            section,
            "clamp_commands_to_measured_state",
        ),
    )


def _parse_model_calibration(
    section: Mapping[str, Any],
) -> ModelCalibrationConfig:
    mode = _require_string(
        section,
        "mode",
    )

    if mode not in {
        "yaw",
        "rigid",
    }:
        raise ValueError(
            "model_calibration.mode must be 'yaw' or 'rigid'."
        )

    yaw_sign = _require_float(
        section,
        "yaw_sign",
    )

    if yaw_sign not in {
        -1.0,
        1.0,
    }:
        raise ValueError(
            "model_calibration.yaw_sign must be +1 or -1."
        )

    minimum_samples = _require_positive_int(
        section,
        "minimum_samples",
    )

    maximum_samples = _require_positive_int(
        section,
        "maximum_samples",
    )

    if maximum_samples < minimum_samples:
        raise ValueError(
            "model_calibration.maximum_samples "
            "must be >= minimum_samples."
        )

    return ModelCalibrationConfig(
        enabled=_require_bool(
            section,
            "enabled",
        ),
        require_before_publish=_require_bool(
            section,
            "require_before_publish",
        ),
        collect_automatically=_require_bool(
            section,
            "collect_automatically",
        ),
        estimate_automatically=_require_bool(
            section,
            "estimate_automatically",
        ),
        mode=mode,
        minimum_samples=minimum_samples,
        maximum_samples=maximum_samples,
        minimum_point_count=_require_positive_int(
            section,
            "minimum_point_count",
        ),
        use_hand_point=_require_bool(
            section,
            "use_hand_point",
        ),
        shoulder_relative=_require_bool(
            section,
            "shoulder_relative",
        ),
        estimate_translation=_require_bool(
            section,
            "estimate_translation",
        ),
        maximum_rms_error_metres=_require_positive_float(
            section,
            "maximum_rms_error_metres",
        ),
        maximum_point_error_metres=_require_positive_float(
            section,
            "maximum_point_error_metres",
        ),
        maximum_condition_number=_require_positive_float(
            section,
            "maximum_condition_number",
        ),
        require_motion_between_samples=_require_bool(
            section,
            "require_motion_between_samples",
        ),
        minimum_motion_metres=_require_positive_float(
            section,
            "minimum_motion_metres",
        ),
        reject_reflection=_require_bool(
            section,
            "reject_reflection",
        ),
        yaw_sign=yaw_sign,
    )


def _parse_diagnostics(
    section: Mapping[str, Any],
) -> DiagnosticsConfig:
    recording_section = _require_mapping(
        section,
        "recording",
    )

    recording = RecordingConfig(
        enabled=_require_bool(
            recording_section,
            "enabled",
        ),
        path=_require_string(
            recording_section,
            "path",
        ),
        flush_every_n_records=_require_positive_int(
            recording_section,
            "flush_every_n_records",
        ),
    )

    return DiagnosticsConfig(
        enabled=_require_bool(
            section,
            "enabled",
        ),
        print_enabled=_require_bool(
            section,
            "print_enabled",
        ),
        print_every_n_frames=_require_positive_int(
            section,
            "print_every_n_frames",
        ),
        runtime_warning_seconds=_require_positive_float(
            section,
            "runtime_warning_seconds",
        ),
        skeleton_error_warning=_require_positive_float(
            section,
            "skeleton_error_warning",
        ),
        runtime_state_print_interval_seconds=_require_positive_float(
            section,
            "runtime_state_print_interval_seconds",
        ),
        recording=recording,
    )


def _parse_scheduling(
    section: Mapping[str, Any],
) -> SchedulingConfig:
    return SchedulingConfig(
        robot_state_update_interval_seconds=_require_positive_float(
            section,
            "robot_state_update_interval_seconds",
        ),
        idle_sleep_seconds=_require_non_negative_float(
            section,
            "idle_sleep_seconds",
        ),
        asynchronous_ocra=_require_bool(section, "asynchronous_ocra"),
    )


# =====================================================================
# Network parsing
# =====================================================================

def _parse_network_config(
    path: Path,
) -> ControllerNetworkConfig:
    root = _load_yaml(path)

    _require_string(
        root,
        "schema_version",
    )

    pose = _require_mapping(
        root,
        "pose",
    )

    pose_publisher_section = _require_mapping(
        pose,
        "publisher",
    )

    pose_receiver_section = _require_mapping(
        pose,
        "receiver",
    )

    joint_command = _require_mapping(
        root,
        "joint_command",
    )

    joint_command_publisher_section = _require_mapping(
        joint_command,
        "publisher",
    )

    robot_state = _require_mapping(
        root,
        "robot_state",
    )

    robot_state_receiver_section = _require_mapping(
        robot_state,
        "receiver",
    )

    robot_state_publisher_section = _require_mapping(
        robot_state,
        "publisher",
    )

    evaluation_section = _require_mapping(
        root,
        "evaluation",
    )

    frames_section = _require_mapping(
        root,
        "frames",
    )

    return ControllerNetworkConfig(
        pose_publisher=PosePublisherNetworkConfig(
            destination_host=_require_string(
                pose_publisher_section,
                "destination_host",
            ),
            destination_port=_require_port(
                pose_publisher_section,
                "destination_port",
            ),
            max_fps=_require_positive_float(
                pose_publisher_section,
                "max_fps",
            ),
        ),
        pose_receiver=PoseReceiverNetworkConfig(
            bind_host=_require_string(
                pose_receiver_section,
                "bind_host",
            ),
            bind_port=_require_port(
                pose_receiver_section,
                "bind_port",
            ),
            socket_timeout_seconds=_require_positive_float(
                pose_receiver_section,
                "socket_timeout_seconds",
            ),
            maximum_packet_size_bytes=_require_positive_int(
                pose_receiver_section,
                "maximum_packet_size_bytes",
            ),
        ),
        joint_command_publisher=JointCommandPublisherNetworkConfig(
            destination_host=_require_string(
                joint_command_publisher_section,
                "destination_host",
            ),
            destination_port=_require_port(
                joint_command_publisher_section,
                "destination_port",
            ),
            max_fps=_require_positive_float(
                joint_command_publisher_section,
                "max_fps",
            ),
        ),
        robot_state_receiver=RobotStateReceiverNetworkConfig(
            bind_host=_require_string(
                robot_state_receiver_section,
                "bind_host",
            ),
            bind_port=_require_port(
                robot_state_receiver_section,
                "bind_port",
            ),
            socket_timeout_seconds=_require_positive_float(
                robot_state_receiver_section,
                "socket_timeout_seconds",
            ),
            state_timeout_seconds=_require_positive_float(
                robot_state_receiver_section,
                "state_timeout_seconds",
            ),
            maximum_packet_size_bytes=_require_positive_int(
                robot_state_receiver_section,
                "maximum_packet_size_bytes",
            ),
            reject_out_of_order=_require_bool(
                robot_state_receiver_section,
                "reject_out_of_order",
            ),
            require_semantic_points=_require_bool(
                robot_state_receiver_section,
                "require_semantic_points",
            ),
            require_endpoint_pose=_require_bool(
                robot_state_receiver_section,
                "require_endpoint_pose",
            ),
        ),
        robot_state_publisher=RobotStatePublisherNetworkConfig(
            destination_host=_require_string(
                robot_state_publisher_section,
                "destination_host",
            ),
            controller_destination_port=_require_port(
                robot_state_publisher_section,
                "controller_destination_port",
            ),
            publish_rate_hz=_require_positive_float(
                robot_state_publisher_section,
                "publish_rate_hz",
            ),
            include_semantic_points=_require_bool(
                robot_state_publisher_section,
                "include_semantic_points",
            ),
            include_endpoint_pose=_require_bool(
                robot_state_publisher_section,
                "include_endpoint_pose",
            ),
        ),
        evaluation=EvaluationNetworkConfig(
            enabled=_require_bool(
                evaluation_section,
                "enabled",
            ),
            destination_host=_require_string(
                evaluation_section,
                "destination_host",
            ),
            destination_port=_require_port(
                evaluation_section,
                "destination_port",
            ),
        ),
        frames=FrameConfig(
            reference=_require_string(
                frames_section,
                "reference",
            ),
            shoulder_suffix=_require_string(
                frames_section,
                "shoulder_suffix",
            ),
            elbow_suffix=_require_string(
                frames_section,
                "elbow_suffix",
            ),
            wrist_suffix=_require_string(
                frames_section,
                "wrist_suffix",
            ),
            hand_suffix=_require_string(
                frames_section,
                "hand_suffix",
            ),
        ),
    )


# =====================================================================
# Cross-configuration validation
# =====================================================================

def _validate_cross_configuration(
    config: ControllerConfig,
) -> None:
    number_of_joints = config.robot_model.number_of_joints

    if len(config.robot_model.joint_suffixes) != number_of_joints:
        raise ValueError(
            "robot_model.joint_suffixes count does not match "
            "robot_model.number_of_joints."
        )

    for limb in config.controlled_limbs:
        if limb not in config.robot_model.limb_profiles:
            raise ValueError(
                "No robot_model.limb_profiles entry exists for "
                "controlled limb '{}'.".format(
                    limb
                )
            )

        profile = config.robot_model.limb_profiles[limb]

        if not profile.validated:
            raise ValueError(
                "robot_model.limb_profiles.{} is not validated."
                .format(limb)
            )

        joint_names = config.joint_names(limb)

        if len(joint_names) != number_of_joints:
            raise ValueError(
                "Generated Baxter joint-name count for limb '{}' "
                "does not match robot_model.number_of_joints."
                .format(limb)
            )

        initial = profile.initial_joint_values

        if initial.shape != (
            number_of_joints,
        ):
            raise ValueError(
                "Initial joint values for limb '{}' have incorrect "
                "shape {}.".format(
                    limb,
                    initial.shape,
                )
            )

        for index, suffix in enumerate(
            config.robot_model.joint_suffixes
        ):
            limit = config.robot_model.joint_limits[suffix]
            value = float(initial[index])

            if not limit.minimum <= value <= limit.maximum:
                raise ValueError(
                    "Initial joint value for {}_{}={:.6f} is "
                    "outside [{:.6f}, {:.6f}].".format(
                        limb,
                        suffix,
                        value,
                        limit.minimum,
                        limit.maximum,
                    )
                )

    for semantic_name, index in (
        config.robot_model.reduced_skeleton_indices.items()
    ):
        if index > number_of_joints:
            raise ValueError(
                "robot_model.reduced_skeleton_indices.{}={} "
                "is outside the valid joint-origin range 0..{}."
                .format(
                    semantic_name,
                    index,
                    number_of_joints,
                )
            )

    if (
        config.robot_state_control.require_robot_state
        and not config.runtime.robot_state_enabled
    ):
        raise ValueError(
            "robot_state_control.require_robot_state=true "
            "requires runtime.robot_state_enabled=true."
        )

    if (
        config.model_calibration.require_before_publish
        and not config.model_calibration.enabled
    ):
        raise ValueError(
            "model_calibration.require_before_publish cannot "
            "be true when model_calibration.enabled=false."
        )

    if (
        config.model_calibration.collect_automatically
        and not config.model_calibration.enabled
    ):
        raise ValueError(
            "model_calibration.collect_automatically cannot "
            "be true when model_calibration.enabled=false."
        )

    if (
        config.model_calibration.estimate_automatically
        and not config.model_calibration.enabled
    ):
        raise ValueError(
            "model_calibration.estimate_automatically cannot "
            "be true when model_calibration.enabled=false."
        )


# =====================================================================
# YAML helpers
# =====================================================================

def _load_yaml(
    path: Path,
) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            "Configuration file does not exist: {}".format(
                path
            )
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "YAML root must be a mapping: {}".format(
                path
            )
        )

    return data


def _resolve_path(
    path: str | Path,
) -> Path:
    return Path(
        path
    ).expanduser().resolve()


def _resolve_relative_path(
    value: str,
    project_root: Path,
) -> Path:
    path = Path(
        value
    ).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (
        project_root
        / path
    ).resolve()


def _require_mapping(
    mapping: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    if key not in mapping:
        raise KeyError(
            "Missing required configuration setting: {}".format(
                key
            )
        )

    value = mapping[key]

    if not isinstance(
        value,
        Mapping,
    ):
        raise ValueError(
            "Configuration setting '{}' must be a mapping."
            .format(key)
        )

    return value


def _require_list(
    mapping: Mapping[str, Any],
    key: str,
) -> list[Any]:
    if key not in mapping:
        raise KeyError(
            "Missing required configuration setting: {}".format(
                key
            )
        )

    value = mapping[key]

    if not isinstance(
        value,
        list,
    ):
        raise ValueError(
            "Configuration setting '{}' must be a list."
            .format(key)
        )

    return value


def _require_string(
    mapping: Mapping[str, Any],
    key: str,
) -> str:
    if key not in mapping:
        raise KeyError(
            "Missing required configuration setting: {}".format(
                key
            )
        )

    value = mapping[key]

    if not isinstance(
        value,
        str,
    ):
        raise ValueError(
            "Configuration setting '{}' must be a string."
            .format(key)
        )

    value = value.strip()

    if not value:
        raise ValueError(
            "Configuration setting '{}' must not be empty."
            .format(key)
        )

    return value


def _require_bool(
    mapping: Mapping[str, Any],
    key: str,
) -> bool:
    if key not in mapping:
        raise KeyError(
            "Missing required configuration setting: {}".format(
                key
            )
        )

    value = mapping[key]

    if not isinstance(
        value,
        bool,
    ):
        raise ValueError(
            "Configuration setting '{}' must be bool."
            .format(key)
        )

    return value


def _require_float(
    mapping: Mapping[str, Any],
    key: str,
) -> float:
    if key not in mapping:
        raise KeyError(
            "Missing required configuration setting: {}".format(
                key
            )
        )

    value = mapping[key]

    if isinstance(
        value,
        bool,
    ):
        raise ValueError(
            "Configuration setting '{}' must be numeric, "
            "not bool.".format(
                key
            )
        )

    try:
        converted = float(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Configuration setting '{}' must be numeric."
            .format(key)
        ) from error

    if not np.isfinite(
        converted
    ):
        raise ValueError(
            "Configuration setting '{}' must be finite."
            .format(key)
        )

    return converted


def _require_positive_float(
    mapping: Mapping[str, Any],
    key: str,
) -> float:
    value = _require_float(
        mapping,
        key,
    )

    if value <= 0.0:
        raise ValueError(
            "Configuration setting '{}' must be > 0."
            .format(key)
        )

    return value


def _require_non_negative_float(
    mapping: Mapping[str, Any],
    key: str,
) -> float:
    value = _require_float(
        mapping,
        key,
    )

    if value < 0.0:
        raise ValueError(
            "Configuration setting '{}' must be >= 0."
            .format(key)
        )

    return value


def _require_int(
    mapping: Mapping[str, Any],
    key: str,
) -> int:
    if key not in mapping:
        raise KeyError(
            "Missing required configuration setting: {}".format(
                key
            )
        )

    value = mapping[key]

    if isinstance(
        value,
        bool,
    ):
        raise ValueError(
            "Configuration setting '{}' must be an integer, "
            "not bool.".format(
                key
            )
        )

    if not isinstance(
        value,
        int,
    ):
        raise ValueError(
            "Configuration setting '{}' must be an integer."
            .format(key)
        )

    return value


def _require_positive_int(
    mapping: Mapping[str, Any],
    key: str,
) -> int:
    value = _require_int(
        mapping,
        key,
    )

    if value <= 0:
        raise ValueError(
            "Configuration setting '{}' must be > 0."
            .format(key)
        )

    return value


def _require_non_negative_int(
    mapping: Mapping[str, Any],
    key: str,
) -> int:
    value = _require_int(
        mapping,
        key,
    )

    if value < 0:
        raise ValueError(
            "Configuration setting '{}' must be >= 0."
            .format(key)
        )

    return value


def _require_port(
    mapping: Mapping[str, Any],
    key: str,
) -> int:
    value = _require_int(
        mapping,
        key,
    )

    if not 1 <= value <= 65535:
        raise ValueError(
            "Configuration setting '{}' must be between "
            "1 and 65535.".format(
                key
            )
        )

    return value


def _require_array(
    mapping: Mapping[str, Any],
    key: str,
    shape: Tuple[int, ...],
) -> FloatArray:
    if key not in mapping:
        raise KeyError(
            "Missing required configuration setting: {}".format(
                key
            )
        )

    array = np.asarray(
        mapping[key],
        dtype=np.float64,
    )

    if array.shape != shape:
        raise ValueError(
            "Configuration setting '{}' must have shape {}, "
            "received {}.".format(
                key,
                shape,
                array.shape,
            )
        )

    if not np.all(
        np.isfinite(array)
    ):
        raise ValueError(
            "Configuration setting '{}' contains NaN or "
            "infinite values.".format(
                key
            )
        )

    return array.copy()


def _require_positive_vector(
    mapping: Mapping[str, Any],
    key: str,
    length: int,
) -> FloatArray:
    vector = _require_array(
        mapping,
        key,
        (length,),
    )

    if np.any(
        vector <= 0.0
    ):
        raise ValueError(
            "Configuration setting '{}' must contain only "
            "positive values.".format(
                key
            )
        )

    return vector


# =====================================================================
# Matrix validation
# =====================================================================

def _validate_rotation_matrix(
    matrix: FloatArray,
    name: str,
) -> None:
    if matrix.shape != (
        3,
        3,
    ):
        raise ValueError(
            "{} must have shape (3, 3).".format(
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
        atol=1.0e-5,
    ):
        raise ValueError(
            "{} must be orthonormal.".format(
                name
            )
        )

    determinant = float(
        np.linalg.det(matrix)
    )

    if not np.isclose(
        determinant,
        1.0,
        atol=1.0e-5,
    ):
        raise ValueError(
            "{} must have determinant +1, received {}."
            .format(
                name,
                determinant,
            )
        )


def _validate_homogeneous_transform(
    matrix: FloatArray,
    name: str,
) -> None:
    if matrix.shape != (
        4,
        4,
    ):
        raise ValueError(
            "{} must have shape (4, 4).".format(
                name
            )
        )

    expected_final_row = np.asarray(
        [
            0.0,
            0.0,
            0.0,
            1.0,
        ],
        dtype=np.float64,
    )

    if not np.allclose(
        matrix[3],
        expected_final_row,
        atol=1.0e-8,
    ):
        raise ValueError(
            "{} must have homogeneous final row "
            "[0, 0, 0, 1].".format(
                name
            )
        )

    _validate_rotation_matrix(
        matrix[:3, :3],
        "{} rotation".format(
            name
        ),
    )