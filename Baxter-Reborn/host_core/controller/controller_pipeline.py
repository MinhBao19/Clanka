from __future__ import annotations

import math
import time

from typing import Any, Dict, Mapping, Optional

import numpy as np
from numpy.typing import NDArray

from controller.controller_config import ControllerConfig
from controller.trajectory_generator import MeasuredStateTrajectoryGenerator
from controller.joint_stall_watchdog import JointStallWatchdog
from controller.dual_arm_executor import LimbSolve
from controller.diagnostics import ControllerDiagnostics
from controller.joint_command_publisher import JointCommandPublisher
from controller.retargeting.human_arm_preprocessor import (
    HumanArmPreprocessor,
    ProcessedHumanArm,
    extract_arm_from_landmarks,
)
from controller.retargeting.model_calibration import (
    ModelCalibration,
    ModelCalibrationResult,
)
from controller.retargeting.ocra_optimizer import OCRAOptimizer
from controller.retargeting.optimization_result import OptimizationResult
from communication.robot_state_receiver import (
    BaxterMeasuredState,
    RobotStateReceiver,
)

from evaluation.data.recorder import ExperimentRecorder


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12


class ControllerPipeline:
    """
    High-level dual-arm human-to-Baxter retargeting pipeline.

    Input:
        One validated upper_body_pose packet containing both human arms.

    Processing per limb:

        human arm
            -> HumanArmPreprocessor
            -> OCRAOptimizer
            -> measured-state safety limiter
            -> JointCommandPublisher

    One independent processing chain is maintained for each enabled limb.

    Example:

        left:
            left preprocessor
            left optimiser
            left measured state
            left previous command

        right:
            right preprocessor
            right optimiser
            right measured state
            right previous command

    Both limbs share:

        pose receiver
        robot-state receiver socket
        joint-command publisher socket
        diagnostics
    """

    def __init__(
        self,
        config: ControllerConfig,
        human_arm_preprocessors: Mapping[
            str,
            HumanArmPreprocessor,
        ],
        optimizers: Mapping[
            str,
            OCRAOptimizer,
        ],
        joint_publisher: JointCommandPublisher,
        diagnostics: ControllerDiagnostics,
        robot_state_receiver: Optional[
            RobotStateReceiver
        ],
        model_calibrations: Optional[
            Mapping[str, ModelCalibration]
        ],
        experiment_recorder: Optional[ExperimentRecorder] = None,
    ) -> None:
        self.config = config

        self.runtime_config = (
            config.runtime
        )

        self.robot_state_config = (
            config.robot_state_control
        )

        self.calibration_config = (
            config.model_calibration
        )

        self.controlled_limbs = tuple(
            config.controlled_limbs
        )

        self.human_arm_preprocessors = dict(
            human_arm_preprocessors
        )

        self.optimizers = dict(
            optimizers
        )

        self.joint_publisher = (
            joint_publisher
        )

        self.diagnostics = (
            diagnostics
        )

        self.robot_state_receiver = (
            robot_state_receiver
        )

        self.model_calibrations = (
            {}
            if model_calibrations is None
            else dict(model_calibrations)
        )

        self.experiment_recorder = experiment_recorder
        # In async mode only the per-arm workers touch mutable OCRA state.
        self.async_ocra_enabled = False


        # =============================================================
        # Joint safety
        # =============================================================

        self.maximum_measured_joint_step = np.asarray(
            self.robot_state_config.maximum_measured_joint_step,
            dtype=np.float64,
        ).copy()

        self.trajectory_generator = MeasuredStateTrajectoryGenerator(
            maximum_step=self.maximum_measured_joint_step,
            clamp=self.robot_state_config.clamp_commands_to_measured_state,
            require_state=self.robot_state_config.require_robot_state,
        )
        watchdog_config = self.robot_state_config.stall_watchdog
        self.stall_watchdog = (
            None if watchdog_config is None
            else JointStallWatchdog(**vars(watchdog_config))
        )

        # =============================================================
        # Per-limb runtime state
        # =============================================================

        self.last_valid_pose_monotonic_time: Dict[
            str,
            Optional[float],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }
        self.last_valid_pose_source_timestamp: Dict[str, Optional[float]] = {
            limb: None for limb in self.controlled_limbs
        }

        self.last_processed_sequence_id: Dict[
            str,
            Optional[int],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        self.last_joint_command: Dict[
            str,
            Optional[Dict[str, float]],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        # Metadata for the latest accepted P2. Only its first published
        # P3 command is a new supervised P1/P2 label; later P3 steps are
        # execution history, not duplicate labels.
        self._active_target_sources: Dict[str, Optional[Dict[str, Any]]] = {
            limb: None for limb in self.controlled_limbs
        }
        # Latch the measured P4 when entering a hold. A stale pose must
        # not keep pulling the robot towards the previous moving target.
        self._hold_position_by_limb: Dict[str, Optional[Dict[str, float]]] = {
            limb: None for limb in self.controlled_limbs
        }
        # A rejected input explicitly holds its own arm until a fresh P2.
        self._hold_due_to_rejection = {limb: False for limb in self.controlled_limbs}
        # Unlike transient perception rejection, a detected joint stall is
        # latched until an explicit controller reset/restart. Never silently
        # re-arm on the next accepted P1 packet.
        self._hold_due_to_stall = {limb: False for limb in self.controlled_limbs}

        self.last_result: Dict[
            str,
            Optional[OptimizationResult],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        self.last_processed_arm: Dict[
            str,
            Optional[ProcessedHumanArm],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        self.last_robot_state: Dict[
            str,
            Optional[BaxterMeasuredState],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        self.last_calibration_result: Dict[
            str,
            Optional[ModelCalibrationResult],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        self.last_orientation_error_degrees: Dict[
            str,
            Optional[float],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        self.last_orientation_error_radians: Dict[
            str,
            Optional[float],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        self._optimizer_initialized_from_robot_state = {
            limb: False
            for limb in self.controlled_limbs
        }

        self._last_calibration_state_session: Dict[
            str,
            Optional[str],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        self._last_calibration_state_sequence: Dict[
            str,
            Optional[int],
        ] = {
            limb: None
            for limb in self.controlled_limbs
        }

        # =============================================================
        # Global counters
        # =============================================================

        self.received_packets = 0
        self.processed_packets = 0
        self.rejected_packets = 0

        self.published_commands = 0
        self.rate_limited_commands = 0
        self.fallback_commands = 0
        self.hold_commands = 0

        self.robot_state_rejections = 0
        self.calibration_blocked_commands = 0
        self.measured_step_rejections = 0
        self.measured_step_clamps = 0

        self.calibration_samples_added = 0
        self.calibration_samples_rejected = 0
        self.calibration_attempts = 0
        self.calibration_acceptances = 0
        self.calibration_rejections = 0

        # =============================================================
        # Per-limb counters
        # =============================================================

        self.published_commands_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self.rejected_packets_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self.fallback_commands_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self.hold_commands_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self.measured_step_clamps_by_limb = {
            limb: 0
            for limb in self.controlled_limbs
        }

        self._validate_configuration()

    # =================================================================
    # Runtime state
    # =================================================================

    def calibration_enabled(
        self,
        limb: str,
    ) -> bool:
        limb = self._validate_limb(
            limb
        )

        return (
            self.calibration_config.enabled
            and limb in self.model_calibrations
        )

    def calibration_ready(
        self,
        limb: str,
    ) -> bool:
        limb = self._validate_limb(
            limb
        )

        if not self.calibration_enabled(
            limb
        ):
            return True

        calibration = (
            self.model_calibrations[
                limb
            ]
        )

        return (
            calibration.is_calibrated
        )

    @property
    def controller_ready(
        self,
    ) -> bool:
        for limb in self.controlled_limbs:
            if (
                self.robot_state_config.require_robot_state
                and self._latest_robot_state(
                    limb=limb,
                    require_fresh=True,
                )
                is None
            ):
                return False

            if (
                self.calibration_config.require_before_publish
                and not self.calibration_ready(
                    limb
                )
            ):
                return False

        return True

    @property
    def runtime_state(
        self,
    ) -> str:
        for limb in self.controlled_limbs:
            if (
                self.robot_state_config.require_robot_state
                and self._latest_robot_state(
                    limb=limb,
                    require_fresh=True,
                )
                is None
            ):
                return (
                    "WAITING_FOR_ROBOT_STATE"
                )

        for limb in self.controlled_limbs:
            if (
                self.calibration_enabled(
                    limb
                )
                and not self.calibration_ready(
                    limb
                )
            ):
                return "CALIBRATING"

        return "READY"

    # =================================================================
    # Human pose processing
    # =================================================================

    def process(
        self,
        packet: Mapping[str, Any],
    ) -> bool:
        """
        Process one human pose packet for every configured limb.

        Returns True when at least one limb publishes a UDP command.
        """

        self.received_packets += 1

        sequence_id = int(
            packet["sequence_id"]
        )

        source_timestamp = float(
            packet["timestamp"]
        )

        any_published = False
        any_processed = False

        for limb in self.controlled_limbs:
            published = self._process_limb(
                limb=limb,
                packet=packet,
                sequence_id=sequence_id,
                source_timestamp=source_timestamp,
            )

            if published:
                any_published = True

            if (
                self.last_processed_sequence_id[
                    limb
                ]
                == sequence_id
            ):
                any_processed = True

        if any_processed:
            self.processed_packets += 1

        return any_published

    def _process_limb(
        self,
        limb: str,
        packet: Mapping[str, Any],
        sequence_id: int,
        source_timestamp: float,
    ) -> bool:
        """
        Process one limb independently.

        A failure on one arm does not stop the other arm.
        """
        if getattr(self, "_hold_due_to_stall", {}).get(limb, False):
            return False

        processed_arm: Optional[
            ProcessedHumanArm
        ] = None

        measured_state: Optional[
            BaxterMeasuredState
        ] = None

        result: Optional[
            OptimizationResult
        ] = None

        try:
            self._validate_controlled_arm(
                packet=packet,
                limb=limb,
            )

            measured_state = (
                self._prepare_robot_state_for_cycle(
                    limb
                )
            )

            human_arm_input = (
                extract_arm_from_landmarks(
                    landmarks=packet["landmarks"],
                    side=limb,
                    timestamp=source_timestamp,
                    sequence_id=sequence_id,
                )
            )

            processed_arm = (
                self.human_arm_preprocessors[
                    limb
                ].process(
                    human_arm_input
                )
            )

            desired_hand_rotation = (
                self._extract_hand_rotation(
                    packet=packet,
                    limb=limb,
                )
            )

            controller_input_sequence_id = None

            if self.experiment_recorder is not None:
                controller_input_sequence_id = (
                    self.experiment_recorder.record_controller_input(
                        limb=limb,

                        shoulder=processed_arm.shoulder,
                        elbow=processed_arm.elbow,
                        wrist=processed_arm.wrist,

                        hand_orientation=desired_hand_rotation,

                        confidence=processed_arm.confidence,
                        valid=True,

                        source_timestamp=source_timestamp,
                        source_sequence_id=sequence_id,
                    )
                )

            result = (
                self.optimizers[
                    limb
                ].solve(
                    processed_arm,
                    desired_hand_rotation=desired_hand_rotation,
                )
            )

            # A pose that became stale during a slow synchronous solve
            # must not generate a new robot target.
            if (
                source_timestamp > 1.0e8
                and time.time() - source_timestamp > self.runtime_config.maximum_pose_age_seconds
            ):
                raise RuntimeError("Human pose expired during OCRA optimisation")

            self.last_result[
                limb
            ] = result

            self.last_processed_arm[
                limb
            ] = processed_arm

            self.last_processed_sequence_id[
                limb
            ] = sequence_id

            self.last_valid_pose_monotonic_time[
                limb
            ] = time.monotonic()
            self.last_valid_pose_source_timestamp[limb] = source_timestamp

            self.diagnostics.warn_if_needed(
                result
            )

            if not result.accepted:
                # A rejected optimisation must not keep executing an old
                # target. The fallback is an explicit hold, not a new P2.
                self.trajectory_generator.clear_target(limb)
                self._active_target_sources[limb] = None
                self.rejected_packets += 1
                self.rejected_packets_by_limb[limb] += 1

                published = False
                if result.used_fallback and self.runtime_config.publish_fallback_commands:
                    self.fallback_commands += 1
                    self.fallback_commands_by_limb[limb] += 1
                    published = self._hold_last_command_for_limb(limb)

                self._record_event(
                    event="optimization_rejected",
                    limb=limb,
                    source_packet=packet,
                    processed_arm=processed_arm,
                    optimization_result=result,
                    measured_state=measured_state,
                    command_published=published,
                )
                return published

            if (
                self.calibration_config.require_before_publish
                and not self.calibration_ready(limb)
            ):
                self.calibration_blocked_commands += 1
                self.trajectory_generator.clear_target(limb)
                self._active_target_sources[limb] = None
                self._record_event(
                    event="calibration_not_ready",
                    limb=limb,
                    source_packet=packet,
                    processed_arm=processed_arm,
                    optimization_result=result,
                    measured_state=measured_state,
                    command_published=False,
                )
                return False

            # A newly accepted target ends the previous hold state.
            self._hold_position_by_limb[limb] = None

            # P2 persists independently of the clamped P3 command.
            self.trajectory_generator.set_target(
                limb, result.joint_positions, self.optimizers[limb].robot_model
            )
            self._active_target_sources[limb] = {
                "source_timestamp": source_timestamp,
                "source_sequence_id": sequence_id,
                "confidence": processed_arm.confidence,
                "controller_input_sequence_id": controller_input_sequence_id,
                "label_pending": True,
                "optimizer_success": bool(result.success),
            }

            # Refresh P4 AFTER the solve, not the P4 snapshot taken before
            # potentially expensive OCRA optimisation.
            published = self._publish_active_target_step(limb=limb)
            self._record_event(
                event="optimized_command",
                limb=limb,
                source_packet=packet,
                processed_arm=processed_arm,
                optimization_result=result,
                measured_state=measured_state,
                command_published=published,
                command=self.last_joint_command[limb] if published else None,
            )
            return published

        except (
            KeyError,
            TypeError,
            ValueError,
            RuntimeError,
        ) as error:
            self.rejected_packets += 1

            self.rejected_packets_by_limb[
                limb
            ] += 1

            # Do not continue executing a target after a processing error.
            # OCRA's last accepted P2 remains its own warm start.
            self.trajectory_generator.clear_target(limb)
            self._active_target_sources[limb] = None

            self._record_event(
                event="packet_rejected",
                limb=limb,
                source_packet=packet,
                processed_arm=processed_arm,
                optimization_result=result,
                measured_state=measured_state,
                command_published=False,
                error=str(
                    error
                ),
            )

            return False

    # =================================================================
    # Asynchronous OCRA: worker-only solve and main-thread commit
    # =================================================================

    def enable_async_ocra(self) -> None:
        """Call before workers start. Calibration is not worker-safe yet."""
        if self.calibration_config.enabled:
            raise RuntimeError(
                "Asynchronous OCRA requires model_calibration.enabled: false. "
                "Calibrate offline and install verified geometry first."
            )
        self.async_ocra_enabled = True

    def solve_limb_candidate(self, limb: str, packet: Mapping[str, Any]) -> LimbSolve:
        """Worker thread: use ONLY this limb's preprocessor and optimiser.

        No UDP publication, experiment recording or target-state writes occur
        here. The main thread owns all those side effects.
        """
        sequence_id = int(packet["sequence_id"])
        source_timestamp = float(packet["timestamp"])
        start = time.monotonic()
        processed_arm = None
        measured_state = None
        rotation = None
        result = None
        error = None
        error_code = None
        stage = "arm_validation"
        try:
            self._validate_controlled_arm(packet, limb)
            # Robot-state receiver.latest_state is lock-protected. This also
            # initialises the limb's optimiser exactly once on its worker.
            stage = "robot_state"
            measured_state = self._prepare_robot_state_for_cycle(limb)
            # Experimental search uses fresh measured P4 as its search seed.
            # This is worker-owned and does not overwrite OCRA's P2 history.
            if hasattr(self.optimizers[limb], "set_measured_joint_state"):
                self.optimizers[limb].set_measured_joint_state(
                    None if measured_state is None else measured_state.joint_positions
                )
            if hasattr(self.optimizers[limb], "set_measured_robot_state"):
                self.optimizers[limb].set_measured_robot_state(measured_state)
            stage = "arm_preprocess"
            arm_input = extract_arm_from_landmarks(
                landmarks=packet["landmarks"], side=limb,
                timestamp=source_timestamp, sequence_id=sequence_id,
            )
            processed_arm = self.human_arm_preprocessors[limb].process(arm_input)
            stage = "hand_orientation"
            rotation = self._extract_hand_rotation(packet, limb)
            stage = "optimizer"
            result = self.optimizers[limb].solve(
                processed_arm, desired_hand_rotation=rotation,
            )
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            error = str(exc)
            if stage == "arm_validation" and "is invalid" in error:
                error_code = "invalid_arm"
            elif stage == "hand_orientation" and "orientation" in error.lower():
                error_code = "missing_orientation"
            elif stage == "arm_preprocess" and "confidence" in error.lower():
                error_code = "low_confidence"
            else:
                error_code = stage
        return LimbSolve(
            limb=limb, packet=packet, sequence_id=sequence_id,
            source_timestamp=source_timestamp, processed_arm=processed_arm,
            desired_hand_rotation=rotation, measured_state=measured_state,
            optimization_result=result, error=error, error_code=error_code,
            elapsed_seconds=time.monotonic() - start,
        )

    def block_unsafe_pose(self, packet: Mapping[str, Any]) -> None:
        """Immediate main-thread hold for fallback/source-transition frames.

        The sequence barrier also prevents an older asynchronous OCRA result
        from installing P2 after a later frame has been declared unsafe.
        """
        metadata = packet.get("perception_metadata") or {}
        if not metadata.get("pose_guard_blocked", False):
            return
        sequence_id = int(packet["sequence_id"])
        for limb in self.controlled_limbs:
            previous = self.last_processed_sequence_id[limb]
            if previous is not None and sequence_id <= previous:
                continue
            self.last_processed_sequence_id[limb] = sequence_id
            if not self._hold_due_to_rejection[limb]:
                # Latch the measured position on entry, not anew on every
                # unsafe frame (otherwise a drifting robot could be followed).
                self._hold_position_by_limb[limb] = None
            self._hold_due_to_rejection[limb] = True
            self.trajectory_generator.clear_target(limb)
            self._active_target_sources[limb] = None
            self._hold_last_command_for_limb(limb)

    def commit_limb_candidate(self, candidate: LimbSolve) -> bool:
        """Main thread: accept only fresh results and install retained P2.

        P3 is sent on the command clock, never from an OCRA worker.
        """
        limb = self._validate_limb(candidate.limb)
        if getattr(self, "_hold_due_to_stall", {}).get(limb, False):
            return False
        packet = candidate.packet
        source_timestamp = candidate.source_timestamp
        sequence_id = candidate.sequence_id
        previous = self.last_processed_sequence_id[limb]
        if previous is not None and sequence_id <= previous:
            return False
        # An old solve must never replace a newer target, or restart a hold.
        if source_timestamp > 1.0e8 and (
            time.time() - source_timestamp > self.runtime_config.maximum_pose_age_seconds
            or source_timestamp - time.time() > self.runtime_config.maximum_future_timestamp_seconds
        ):
            self._record_event(
                event="expired_optimization_result", limb=limb,
                source_packet=packet, processed_arm=candidate.processed_arm,
                optimization_result=candidate.optimization_result,
                measured_state=candidate.measured_state,
                command_published=False,
                error="OCRA result expired before command executor could accept it",
            )
            return False

        processed_arm = candidate.processed_arm
        result = candidate.optimization_result
        self.received_packets += 1
        if processed_arm is not None:
            self.last_processed_sequence_id[limb] = sequence_id
            self.last_processed_arm[limb] = processed_arm
            self.processed_packets += 1
        if candidate.error is not None or result is None:
            # Brief landmark/hand dropouts are common with two moving arms.
            # Keep the previous P2 only for a bounded grace period. Do not
            # extend the timeout on repeated invalid observations.
            source = self._active_target_sources.get(limb)
            if (
                candidate.error_code in {"invalid_arm", "missing_orientation", "low_confidence"}
                and not (packet.get("perception_metadata") or {}).get("pose_guard_blocked", False)
                and source is not None
                and source["source_timestamp"] > 1.0e8
                and time.time() - source["source_timestamp"]
                    <= self.runtime_config.perception_dropout_grace_seconds
            ):
                self._record_event(
                    event="transient_perception_dropout", limb=limb,
                    source_packet=packet, processed_arm=processed_arm,
                    optimization_result=result, measured_state=candidate.measured_state,
                    command_published=False, error=candidate.error,
                )
                return False
            self._hold_due_to_rejection[limb] = True
            self.rejected_packets += 1
            self.rejected_packets_by_limb[limb] += 1
            self.trajectory_generator.clear_target(limb)
            self._active_target_sources[limb] = None
            self._record_event(
                event="packet_rejected", limb=limb, source_packet=packet,
                processed_arm=processed_arm, optimization_result=result,
                measured_state=candidate.measured_state,
                command_published=False, error=candidate.error,
            )
            return False

        controller_input_sequence_id = None
        if self.experiment_recorder is not None:
            controller_input_sequence_id = self.experiment_recorder.record_controller_input(
                limb=limb, shoulder=processed_arm.shoulder,
                elbow=processed_arm.elbow, wrist=processed_arm.wrist,
                hand_orientation=candidate.desired_hand_rotation,
                confidence=processed_arm.confidence, valid=True,
                source_timestamp=source_timestamp,
                source_sequence_id=sequence_id,
            )
        self.last_result[limb] = result
        self.diagnostics.warn_if_needed(result)
        if not result.accepted:
            self._hold_due_to_rejection[limb] = True
            self.rejected_packets += 1
            self.rejected_packets_by_limb[limb] += 1
            self.trajectory_generator.clear_target(limb)
            self._active_target_sources[limb] = None
            self._record_event(
                event="optimization_rejected", limb=limb,
                source_packet=packet, processed_arm=processed_arm,
                optimization_result=result, measured_state=candidate.measured_state,
                command_published=False,
            )
            return False
        if self.calibration_config.require_before_publish and not self.calibration_ready(limb):
            self.calibration_blocked_commands += 1
            self.trajectory_generator.clear_target(limb)
            self._active_target_sources[limb] = None
            return False

        try:
            self.trajectory_generator.set_target(
                limb, result.joint_positions, self.optimizers[limb].robot_model
            )
        except ValueError as exc:
            self._hold_due_to_rejection[limb] = True
            self.rejected_packets += 1
            self.rejected_packets_by_limb[limb] += 1
            self.trajectory_generator.clear_target(limb)
            self._active_target_sources[limb] = None
            self._record_event(
                event="packet_rejected", limb=limb,
                source_packet=packet, processed_arm=processed_arm,
                optimization_result=result, measured_state=candidate.measured_state,
                command_published=False, error=str(exc),
            )
            return False

        self._hold_position_by_limb[limb] = None
        self._hold_due_to_rejection[limb] = False
        self.last_valid_pose_monotonic_time[limb] = time.monotonic()
        self.last_valid_pose_source_timestamp[limb] = source_timestamp
        self._active_target_sources[limb] = {
            "source_timestamp": source_timestamp,
            "source_sequence_id": sequence_id,
            "confidence": processed_arm.confidence,
            "controller_input_sequence_id": controller_input_sequence_id,
            "label_pending": True,
            "optimizer_success": bool(result.success),
        }
        self._record_event(
            event="optimized_target_ready", limb=limb,
            source_packet=packet, processed_arm=processed_arm,
            optimization_result=result, measured_state=candidate.measured_state,
            command_published=False,
        )
        return True

    # =================================================================
    # Independent P2 -> P3 execution
    # =================================================================

    def _clamp_roll_target(self, limb: str, joint_positions: Mapping[str, float]):
        """Apply a wrist-only roll offset without changing the OCRA result."""
        model = self.optimizers[limb].robot_model
        target = dict(joint_positions)
        name = limb + "_w2"
        target[name] += np.pi / 2 if limb == "left" else -np.pi / 2
        bounded = model.joint_vector_to_dict(
            model.clamp_joint_values(model.joint_dict_to_vector(target))
        )
        # Preserve all other joint targets; saturate only wrist roll.
        target[name] = float(bounded[name])
        return target

    def _publish_active_target_step(self, limb: str) -> bool:
        if getattr(self, "_hold_due_to_stall", {}).get(limb, False):
            return False
        target = self.trajectory_generator.target(limb)
        source = self._active_target_sources.get(limb)
        if target is None or source is None:
            return False

        source_age = time.time() - source["source_timestamp"]
        if self.pose_is_stale(limb) or (
            source["source_timestamp"] > 1.0e8
            and source_age > self.runtime_config.maximum_pose_age_seconds
        ):
            self.trajectory_generator.clear_target(limb)
            self._active_target_sources[limb] = None
            return False

        # Never clamp a new P3 against the P4 snapshot from before the
        # optimiser ran. Read the freshest available measured state now.
        measured_state = self._latest_robot_state(limb, require_fresh=True)
        if self.robot_state_config.require_robot_state and measured_state is None:
            return False
        if self.calibration_config.require_before_publish and not self.calibration_ready(limb):
            return False

        corrected_target = self._clamp_roll_target(limb, target)
        command = self._enforce_measured_state_step(
            limb=limb, joint_positions=corrected_target, measured_state=measured_state
        )
        if command is None:
            # No unsafe command is transmitted. Keep target only if the
            # measured state is temporarily missing, not if rejected.
            if self.trajectory_generator.last_decision[limb].status == "rejected":
                self.trajectory_generator.clear_target(limb)
                self._active_target_sources[limb] = None
            return False

        # A P3 which stays one clamp step away from an immobile P4 is
        # not successful tracking. Detect it before transmitting another
        # ineffective command; leave the other arm running normally.
        if getattr(self, "stall_watchdog", None) is not None and measured_state is not None:
            model = self.optimizers[limb].robot_model
            measured_positions = model.joint_vector_to_dict(
                np.asarray(measured_state.joint_positions, dtype=np.float64)
            )
            stall = self.stall_watchdog.observe(
                limb=limb, desired=corrected_target, command=command,
                measured=measured_positions, now=time.monotonic(),
            )
            if stall is not None:
                self._hold_due_to_stall[limb] = True
                self.trajectory_generator.clear_target(limb)
                self._active_target_sources[limb] = None
                self._hold_position_by_limb[limb] = None
                message = (
                    "JOINT STALL: {} {} | no progress {:.4f} rad in {:.1f}s "
                    "| P2-P4 {:.3f} rad | P3-P4 {:.3f} rad. "
                    "Holding this limb; check/reset Gazebo and restart host controller."
                ).format(
                    limb, stall.joint_name, stall.measured_progress_rad,
                    stall.duration_seconds, stall.desired_error_rad,
                    stall.command_error_rad,
                )
                print(message, flush=True)
                self._record_event(
                    event="joint_stall", limb=limb,
                    source_packet={
                        "timestamp": source["source_timestamp"],
                        "sequence_id": source["source_sequence_id"],
                    },
                    processed_arm=self.last_processed_arm.get(limb),
                    optimization_result=self.last_result.get(limb),
                    measured_state=measured_state,
                    command_published=False, error=message,
                )
                # Send an immediate measured-position hold even if periodic
                # hold retransmission is disabled in YAML.
                self._hold_last_command_for_limb(limb)
                return False

        published = self.joint_publisher.publish(
            limb=limb,
            joint_positions=command,
            source_timestamp=source["source_timestamp"],
            source_sequence_id=source["source_sequence_id"],
            source_confidence=source["confidence"],
            hold=False,
        )
        if not published:
            self.rate_limited_commands += 1
            return False

        self.last_joint_command[limb] = dict(command)
        self.published_commands += 1
        self.published_commands_by_limb[limb] += 1

        # Do not create duplicate P1/P2 training labels when P3 continues
        # towards a retained P2 without a new human observation.
        first_step = bool(source["label_pending"])
        if self.experiment_recorder is not None:
            decision = self.trajectory_generator.last_decision[limb]
            self.experiment_recorder.record_command(
                limb=limb,
                desired_joint_positions=target,
                sent_joint_positions=command,
                source_timestamp=source["source_timestamp"],
                source_sequence_id=source["source_sequence_id"],
                # Same originating P1 for all steps, but only the first
                # step has accepted=True and therefore creates a P2 label.
                controller_input_sequence_id=source["controller_input_sequence_id"],
                hold=False,
                valid=True,
                controller_metadata={
                    "accepted": first_step,
                    "fallback": False,
                    "optimizer_success": source["optimizer_success"],
                    "command_type": "new_target" if first_step else "trajectory_follow",
                    "trajectory_status": decision.status,
                    "trajectory_requested_step_rad": decision.maximum_requested_step,
                },
            )
        source["label_pending"] = False
        return True

    def advance_targets(self) -> bool:
        """Execute cached P2 targets without requiring another P1/OCRA solve.

        Call on the command clock. Every command is still checked against
        fresh measured P4 and the existing host joint-step safety boundary.
        """
        any_published = False
        for limb in self.controlled_limbs:
            if self._publish_active_target_step(limb):
                any_published = True
        return any_published

    # =================================================================
    # Diagnostics wrapper
    # =================================================================

    def _record_event(
        self,
        event: str,
        limb: str,
        source_packet: Mapping[str, Any],
        processed_arm: Optional[
            ProcessedHumanArm
        ],
        optimization_result: Optional[
            OptimizationResult
        ],
        measured_state: Optional[
            BaxterMeasuredState
        ],
        command_published: bool,
        command: Optional[
            Mapping[str, float]
        ] = None,
        error: Optional[str] = None,
    ) -> None:
        """
        Keep the existing diagnostics API intact.

        The limb is added to the source packet copy so recordings still
        identify which arm generated each event.
        """

        packet_copy = dict(
            source_packet
        )

        packet_copy[
            "controller_limb"
        ] = limb

        self.diagnostics.record_event(
            event=event,
            source_packet=packet_copy,
            processed_arm=processed_arm,
            optimization_result=optimization_result,
            measured_state=measured_state,
            command_published=command_published,
            command=command,
            error=error,
            runtime_state=self.runtime_state,
        )

    # =================================================================
    # Controlled-arm validation
    # =================================================================

    def _validate_controlled_arm(
        self,
        packet: Mapping[str, Any],
        limb: str,
    ) -> None:
        arms = packet[
            "arms"
        ]

        if not isinstance(
            arms,
            Mapping,
        ):
            raise ValueError(
                "arms must be a mapping."
            )

        if limb not in arms:
            raise ValueError(
                "Pose packet does not contain "
                "arm '{}'.".format(
                    limb
                )
            )

        arm = arms[
            limb
        ]

        if not isinstance(
            arm,
            Mapping,
        ):
            raise ValueError(
                "arms.{} must be a mapping."
                .format(
                    limb
                )
            )

        if not bool(
            arm.get(
                "valid",
                False,
            )
        ):
            raise ValueError(
                "Controlled {} arm is invalid."
                .format(
                    limb
                )
            )

    # =================================================================
    # Hand orientation
    # =================================================================

    def _extract_hand_rotation(
        self,
        packet: Mapping[str, Any],
        limb: str,
    ) -> Optional[FloatArray]:
        """
        Extract desired hand orientation for one arm.
        """

        hands = packet.get(
            "hands"
        )

        if not isinstance(
            hands,
            Mapping,
        ):
            return self._handle_missing_orientation(
                "Pose packet does not contain "
                "hands.{}.".format(
                    limb
                )
            )

        hand = hands.get(
            limb
        )

        if not isinstance(
            hand,
            Mapping,
        ):
            return self._handle_missing_orientation(
                "Pose packet does not contain "
                "hands.{}.".format(
                    limb
                )
            )

        if not bool(
            hand.get(
                "valid",
                False,
            )
        ):
            return self._handle_missing_orientation(
                "hands.{} is invalid."
                .format(
                    limb
                )
            )

        orientation = hand.get(
            "orientation"
        )

        if not isinstance(
            orientation,
            Mapping,
        ):
            return self._handle_missing_orientation(
                "hands.{}.orientation is unavailable."
                .format(
                    limb
                )
            )

        if not bool(
            orientation.get(
                "valid",
                False,
            )
        ):
            return self._handle_missing_orientation(
                "hands.{}.orientation is invalid."
                .format(
                    limb
                )
            )

        rotation_value = orientation.get(
            "rotation_matrix"
        )

        if rotation_value is None:
            return self._handle_missing_orientation(
                "hands.{}.orientation.rotation_matrix "
                "is unavailable.".format(
                    limb
                )
            )

        rotation = np.asarray(
            rotation_value,
            dtype=np.float64,
        )

        if rotation.shape != (
            3,
            3,
        ):
            raise ValueError(
                "Hand rotation matrix must have shape "
                "(3, 3), received {}.".format(
                    rotation.shape
                )
            )

        if not np.all(
            np.isfinite(
                rotation
            )
        ):
            raise ValueError(
                "Hand rotation matrix contains "
                "non-finite values."
            )

        identity = np.eye(
            3,
            dtype=np.float64,
        )

        if not np.allclose(
            rotation.T @ rotation,
            identity,
            atol=1.0e-4,
        ):
            raise ValueError(
                "Hand rotation matrix must be orthonormal."
            )

        determinant = float(
            np.linalg.det(
                rotation
            )
        )

        if not np.isclose(
            determinant,
            1.0,
            atol=1.0e-4,
        ):
            raise ValueError(
                "Hand rotation matrix must have determinant "
                "+1, received {}.".format(
                    determinant
                )
            )

        # Fixed calibration belongs in YAML. A world-frame correction
        # pre-multiplies the hand orientation; a hand-local correction
        # post-multiplies it. The old hard-coded right-arm correction
        # was WORLD Z despite its comment claiming LOCAL Z.
        mode = self.config.hand_orientation_calibration[limb].mode
        if mode == "world_z_180":
            correction = np.diag([-1.0, -1.0, 1.0])
            rotation = correction @ rotation
        elif mode == "local_x_180":
            # Flip the across-palm and normal axes, retaining the
            # wrist-to-middle-finger (forward) axis. Candidate for
            # harmonising left/right handedness conventions.
            correction = np.diag([1.0, -1.0, -1.0])
            rotation = rotation @ correction
        elif mode == "local_z_180":
            correction = np.diag([-1.0, -1.0, 1.0])
            rotation = rotation @ correction
        elif mode != "none":
            raise ValueError("Unsupported hand orientation calibration: {}".format(mode))

        return rotation.copy()


    def _handle_missing_orientation(
        self,
        reason: str,
    ) -> Optional[FloatArray]:
        if (
            self.config.retargeting_cost.weights.orientation
            > 0.0
        ):
            raise ValueError(
                reason
                + " Orientation is required because "
                "retargeting_cost.weights.orientation "
                "is greater than zero."
            )

        return None

    # =================================================================
    # Robot-state processing
    # =================================================================

    def update_robot_state_and_calibration(
        self,
    ) -> bool:
        """
        Process measured Baxter state for every limb.

        Returns True when at least one limb had fresh state.
        """

        updated = False

        for limb in self.controlled_limbs:
            state = self._latest_robot_state(
                limb=limb,
                require_fresh=True,
            )

            if state is None:
                continue

            updated = True

            self.last_robot_state[
                limb
            ] = state

            if not getattr(self, "async_ocra_enabled", False):
                self._initialize_or_sync_optimizer(limb=limb, state=state)

            self._collect_calibration_sample(
                limb=limb,
                state=state,
            )

            if not getattr(self, "async_ocra_enabled", False):
                self._diagnose_end_effector_orientation(limb=limb, state=state)

        return updated

    def _prepare_robot_state_for_cycle(
        self,
        limb: str,
    ) -> Optional[BaxterMeasuredState]:
        state = self._latest_robot_state(
            limb=limb,
            require_fresh=True,
        )

        if state is None:
            if (
                self.robot_state_config.require_robot_state
            ):
                self.robot_state_rejections += 1

                raise RuntimeError(
                    "Fresh measured {} robot state "
                    "is required but unavailable."
                    .format(
                        limb
                    )
                )

            return None

        if not getattr(self, "async_ocra_enabled", False):
            self.last_robot_state[limb] = state

        self._initialize_or_sync_optimizer(
            limb=limb,
            state=state,
        )

        return state

    def _latest_robot_state(
        self,
        limb: str,
        require_fresh: bool,
    ) -> Optional[BaxterMeasuredState]:
        if not (
            self.runtime_config.robot_state_enabled
        ):
            return None

        if self.robot_state_receiver is None:
            return None

        return (
            self.robot_state_receiver.latest_state(
                limb=limb,
                require_fresh=require_fresh,
            )
        )

    # =================================================================
    # Optimiser synchronisation
    # =================================================================

    def _initialize_or_sync_optimizer(
        self,
        limb: str,
        state: BaxterMeasuredState,
    ) -> None:
        optimizer = self.optimizers[
            limb
        ]

        if (
            self.robot_state_config.initialize_optimizer_from_robot_state
            and not self._optimizer_initialized_from_robot_state[
                limb
            ]
        ):
            optimizer.reset(
                state.joint_positions
            )

            self._optimizer_initialized_from_robot_state[
                limb
            ] = True

            return

        if (
            self.robot_state_config.continuously_sync_optimizer_state
        ):
            optimizer.set_previous_solution(
                state.joint_positions
            )

    # =================================================================
    # Model calibration
    # =================================================================

    def _collect_calibration_sample(
        self,
        limb: str,
        state: BaxterMeasuredState,
    ) -> None:
        if not self.calibration_enabled(
            limb
        ):
            return

        if not (
            self.calibration_config.collect_automatically
        ):
            return

        calibration = (
            self.model_calibrations.get(
                limb
            )
        )

        if calibration is None:
            return

        if self._state_already_used_for_calibration(
            limb=limb,
            state=state,
        ):
            return

        optimizer = self.optimizers[
            limb
        ]

        model_fk = (
            optimizer.robot_model.forward_kinematics(
                state.joint_positions
            )
        )

        # Support both the old richer FK return object and the newer
        # (origins, transforms) model API.

        if hasattr(
            model_fk,
            "raw_reduced_skeleton",
        ):
            model_points = (
                model_fk.raw_reduced_skeleton
            )

        else:
            model_points = (
                optimizer.robot_model.skeleton_points(
                    state.joint_positions,
                    mode="reduced",
                )
            )

        added = calibration.add_sample(
            measured_state=state,
            model_points=model_points,
        )

        self._last_calibration_state_session[
            limb
        ] = state.session_id

        self._last_calibration_state_sequence[
            limb
        ] = state.sequence_id

        if added:
            self.calibration_samples_added += 1

        else:
            self.calibration_samples_rejected += 1

        if (
            added
            and self.calibration_config.estimate_automatically
            and calibration.can_estimate
        ):
            self._estimate_and_install_calibration(
                limb
            )

    def _state_already_used_for_calibration(
        self,
        limb: str,
        state: BaxterMeasuredState,
    ) -> bool:
        return (
            self._last_calibration_state_session[
                limb
            ]
            == state.session_id
            and
            self._last_calibration_state_sequence[
                limb
            ]
            == state.sequence_id
        )

    def estimate_and_install_calibration(
        self,
        limb: str,
    ) -> bool:
        """
        Public manual calibration trigger for one arm.
        """

        limb = self._validate_limb(
            limb
        )

        return (
            self._estimate_and_install_calibration(
                limb
            )
        )

    def _estimate_and_install_calibration(
        self,
        limb: str,
    ) -> bool:
        calibration = (
            self.model_calibrations.get(
                limb
            )
        )

        if calibration is None:
            return False

        if not self.calibration_enabled(
            limb
        ):
            return False

        self.calibration_attempts += 1

        result = calibration.estimate()

        self.last_calibration_result[
            limb
        ] = result

        if not result.accepted:
            self.calibration_rejections += 1
            return False

        optimizer = self.optimizers[
            limb
        ]

        if hasattr(
            optimizer.robot_model,
            "set_calibration_from_result",
        ):
            optimizer.robot_model.set_calibration_from_result(
                result
            )

        self.calibration_acceptances += 1

        measured_state = (
            self._latest_robot_state(
                limb=limb,
                require_fresh=True,
            )
        )

        if measured_state is not None:
            optimizer.reset(
                measured_state.joint_positions
            )

            self._optimizer_initialized_from_robot_state[
                limb
            ] = True

        else:
            optimizer.reset()

            self._optimizer_initialized_from_robot_state[
                limb
            ] = False

        self.human_arm_preprocessors[
            limb
        ].reset()

        return True

    # =================================================================
    # Measured-state command safety
    # =================================================================

    def _enforce_measured_state_step(
        self,
        limb: str,
        joint_positions: Mapping[str, float],
        measured_state: Optional[BaxterMeasuredState],
    ) -> Optional[Dict[str, float]]:
        """Compatibility adapter; all limiting lives in trajectory_generator."""
        robot_model = self.optimizers[limb].robot_model
        decision = self.trajectory_generator.generate(
            limb=limb,
            joint_positions=joint_positions,
            measured_state=measured_state,
            robot_model=robot_model,
            joint_names=self.config.joint_names(limb),
        )
        if decision.status == "missing_state":
            self.robot_state_rejections += 1
        elif decision.status == "rejected":
            self.measured_step_rejections += 1
        elif decision.status == "clamped":
            self.measured_step_clamps += 1
            self.measured_step_clamps_by_limb[limb] += 1
        return decision.command

    def _joint_vector_to_mapping(
        self,
        limb: str,
        vector: FloatArray,
    ) -> Dict[str, float]:
        robot_model = (
            self.optimizers[
                limb
            ].robot_model
        )

        if hasattr(
            robot_model,
            "joint_vector_to_mapping",
        ):
            return (
                robot_model.joint_vector_to_mapping(
                    vector
                )
            )

        return (
            robot_model.as_joint_mapping(
                vector
            )
        )

    # =================================================================
    # Measured EE diagnostics
    # =================================================================

    def _diagnose_end_effector_orientation(
        self,
        limb: str,
        state: BaxterMeasuredState,
    ) -> Optional[float]:

        if (
            state.end_effector_rotation
            is None
        ):
            self.last_orientation_error_radians[
                limb
            ] = None

            self.last_orientation_error_degrees[
                limb
            ] = None

            return None

        robot_model = (
            self.optimizers[
                limb
            ].robot_model
        )

        measured_joint_values = np.asarray(
            state.joint_positions,
            dtype=np.float64,
        )

        measured_joint_values = (
            robot_model.clamp_joint_values(
                measured_joint_values
            )
        )

        if hasattr(
            robot_model,
            "endpoint_rotation",
        ):
            predicted = (
                robot_model.endpoint_rotation(
                    measured_joint_values
                )
            )

        else:
            fk = (
                robot_model.forward_kinematics(
                    measured_joint_values
                )
            )

            predicted = (
                fk.end_effector_rotation
            )

        measured = (
            state.end_effector_rotation
        )

        relative = (
            measured
            @ predicted.T
        )

        cosine = float(
            (
                np.trace(
                    relative
                )
                - 1.0
            )
            * 0.5
        )

        cosine = float(
            np.clip(
                cosine,
                -1.0,
                1.0,
            )
        )

        angle = float(
            math.acos(
                cosine
            )
        )

        self.last_orientation_error_radians[
            limb
        ] = angle

        self.last_orientation_error_degrees[
            limb
        ] = math.degrees(
            angle
        )

        return (
            self.last_orientation_error_degrees[
                limb
            ]
        )

    # =================================================================
    # Pose timeout
    # =================================================================

    def pose_is_stale(
        self,
        limb: Optional[str] = None,
    ) -> bool:
        if limb is not None:
            limb = self._validate_limb(
                limb
            )

            if getattr(self, "_hold_due_to_rejection", {}).get(limb, False):
                return True
            if getattr(self, "_hold_due_to_stall", {}).get(limb, False):
                return True
            timestamp = (
                self.last_valid_pose_monotonic_time[
                    limb
                ]
            )

            if timestamp is None:
                return False

            source_timestamp = self.last_valid_pose_source_timestamp[limb]
            if source_timestamp is not None and source_timestamp > 1.0e8:
                if time.time() - source_timestamp > self.runtime_config.maximum_pose_age_seconds:
                    return True
            return (
                time.monotonic()
                - timestamp
                > self.runtime_config.maximum_pose_age_seconds
            )

        return any(
            self.pose_is_stale(
                current_limb
            )
            for current_limb
            in self.controlled_limbs
        )

    def hold_last_command(
        self,
        stale_only: bool = False,
    ) -> bool:
        """
        Latch and retransmit a measured-position hold for each limb.

        With stale_only=True, only limbs with expired P1 are held.
        """

        if not (
            self.runtime_config.publish_repeated_hold_commands
        ):
            return False

        any_published = False

        for limb in self.controlled_limbs:
            if stale_only and not self.pose_is_stale(limb):
                continue
            if stale_only:
                self.trajectory_generator.clear_target(limb)
                self._active_target_sources[limb] = None
            if self._hold_last_command_for_limb(
                limb
            ):
                any_published = True

        return any_published

    def _hold_last_command_for_limb(
        self,
        limb: str,
    ) -> bool:
        measured_state = self._latest_robot_state(limb=limb, require_fresh=True)

        if (
            self.robot_state_config.require_robot_state
            and measured_state is None
        ):
            return False

        if (
            self.calibration_config.require_before_publish
            and not self.calibration_ready(
                limb
            )
        ):
            return False

        hold_position = self._hold_position_by_limb[limb]
        if hold_position is None:
            if measured_state is None:
                return False
            robot_model = self.optimizers[limb].robot_model
            hold_position = robot_model.joint_vector_to_dict(
                np.asarray(measured_state.joint_positions, dtype=np.float64)
            )
            # Retain this fixed measured position while the hold persists.
            self._hold_position_by_limb[limb] = dict(hold_position)

        command = self._enforce_measured_state_step(
            limb=limb,
            joint_positions=hold_position,
            measured_state=measured_state,
        )

        if command is None:
            return False

        sequence_id = (
            self.last_processed_sequence_id[
                limb
            ]
        )

        source_sequence_id = (
            0
            if sequence_id is None
            else sequence_id
        )

        processed_arm = (
            self.last_processed_arm[
                limb
            ]
        )

        source_confidence = (
            1.0
            if processed_arm is None
            else processed_arm.confidence
        )

        hold_source_timestamp = time.time()

        published = (
            self.joint_publisher.publish(
                limb=limb,
                joint_positions=command,
                source_timestamp=hold_source_timestamp,
                source_sequence_id=source_sequence_id,
                source_confidence=source_confidence,
                hold=True,
            )
        )

        if (
            published
            and self.experiment_recorder is not None
        ):
            self.experiment_recorder.record_command(
                limb=limb,

                desired_joint_positions=(
                    hold_position
                ),

                sent_joint_positions=(
                    command
                ),

                source_timestamp=(
                    hold_source_timestamp
                ),

                source_sequence_id=(
                    source_sequence_id
                ),

                controller_input_sequence_id=None,

                hold=True,
                valid=True,

                controller_metadata={
                    "command_type": "hold",
                    "safety_reason": (
                        "joint_stall" if getattr(self, "_hold_due_to_stall", {}).get(limb, False)
                        else "stale_or_rejected_pose"
                    ),
                },
            )

        if published:
            self.hold_commands += 1

            self.hold_commands_by_limb[
                limb
            ] += 1

            self.last_joint_command[
                limb
            ] = dict(
                command
            )

            # A hold must not overwrite the last accepted P2 warm start.

        return published

    # =================================================================
    # Reset
    # =================================================================

    def reset(
        self,
        clear_calibration: bool = False,
    ) -> None:
        self.trajectory_generator.reset()
        if getattr(self, "stall_watchdog", None) is not None:
            self.stall_watchdog.reset()
        for limb in self.controlled_limbs:
            preprocessor = (
                self.human_arm_preprocessors[
                    limb
                ]
            )

            optimizer = (
                self.optimizers[
                    limb
                ]
            )

            preprocessor.reset()

            measured_state = (
                self._latest_robot_state(
                    limb=limb,
                    require_fresh=True,
                )
            )

            if (
                measured_state is not None
                and
                self.robot_state_config.initialize_optimizer_from_robot_state
            ):
                optimizer.reset(
                    measured_state.joint_positions
                )

                self._optimizer_initialized_from_robot_state[
                    limb
                ] = True

            else:
                optimizer.reset()

                self._optimizer_initialized_from_robot_state[
                    limb
                ] = False

            self.last_valid_pose_monotonic_time[
                limb
            ] = None
            self.last_valid_pose_source_timestamp[limb] = None

            self.last_processed_sequence_id[
                limb
            ] = None

            self.last_joint_command[
                limb
            ] = None
            self._active_target_sources[limb] = None
            self._hold_position_by_limb[limb] = None
            self._hold_due_to_rejection[limb] = False
            self._hold_due_to_stall[limb] = False

            self.last_result[
                limb
            ] = None

            self.last_processed_arm[
                limb
            ] = None

            if clear_calibration:
                calibration = (
                    self.model_calibrations.get(
                        limb
                    )
                )

                if calibration is not None:
                    calibration.reset()

                if hasattr(
                    optimizer.robot_model,
                    "reset_calibration",
                ):
                    optimizer.robot_model.reset_calibration()

                self.last_calibration_result[
                    limb
                ] = None

                self._last_calibration_state_session[
                    limb
                ] = None

                self._last_calibration_state_sequence[
                    limb
                ] = None

    # =================================================================
    # Status
    # =================================================================

    def status(
        self,
    ) -> Dict[str, Any]:
        limbs = {}

        for limb in self.controlled_limbs:
            state = (
                self._latest_robot_state(
                    limb=limb,
                    require_fresh=False,
                )
            )

            optimizer = (
                self.optimizers[
                    limb
                ]
            )

            calibration = (
                self.model_calibrations.get(
                    limb
                )
            )

            limbs[
                limb
            ] = {
                "last_sequence_id": (
                    self.last_processed_sequence_id[
                        limb
                    ]
                ),

                "pose_is_stale": (
                    self.pose_is_stale(
                        limb
                    )
                ),

                "has_last_command": (
                    self.last_joint_command[limb] is not None
                ),
                "has_active_p2_target": self.trajectory_generator.has_target(limb),

                "published_commands": (
                    self.published_commands_by_limb[
                        limb
                    ]
                ),

                "rejected_packets": (
                    self.rejected_packets_by_limb[
                        limb
                    ]
                ),

                "fallback_commands": (
                    self.fallback_commands_by_limb[
                        limb
                    ]
                ),

                "hold_commands": (
                    self.hold_commands_by_limb[
                        limb
                    ]
                ),

                "measured_step_clamps": (
                    self.measured_step_clamps_by_limb[
                        limb
                    ]
                ),

                "optimizer_initialized_from_robot_state": (
                    self._optimizer_initialized_from_robot_state[
                        limb
                    ]
                ),

                "last_orientation_error_degrees": (
                    self.last_orientation_error_degrees[
                        limb
                    ]
                ),

                "robot_state_available": (
                    state is not None
                ),

                "robot_state_age_seconds": (
                    None
                    if state is None
                    else state.age_seconds
                ),

                "calibration_enabled": (
                    self.calibration_enabled(
                        limb
                    )
                ),

                "calibration_ready": (
                    self.calibration_ready(
                        limb
                    )
                ),

                "calibration_sample_count": (
                    0
                    if calibration is None
                    else calibration.sample_count
                ),

                "optimizer_successful_solutions": (
                    optimizer.successful_solutions
                ),

                "optimizer_rejected_solutions": (
                    optimizer.rejected_solutions
                ),

                "optimizer_consecutive_failures": (
                    optimizer.consecutive_failures
                ),
            }

        return {
            "controlled_limbs": list(
                self.controlled_limbs
            ),

            "runtime_state": (
                self.runtime_state
            ),

            "controller_ready": (
                self.controller_ready
            ),

            "received_packets": (
                self.received_packets
            ),

            "processed_packets": (
                self.processed_packets
            ),

            "rejected_packets": (
                self.rejected_packets
            ),

            "published_commands": (
                self.published_commands
            ),

            "rate_limited_commands": (
                self.rate_limited_commands
            ),

            "fallback_commands": (
                self.fallback_commands
            ),

            "hold_commands": (
                self.hold_commands
            ),

            "robot_state_rejections": (
                self.robot_state_rejections
            ),

            "calibration_blocked_commands": (
                self.calibration_blocked_commands
            ),

            "measured_step_rejections": (
                self.measured_step_rejections
            ),

            "measured_step_clamps": (
                self.measured_step_clamps
            ),

            "calibration_samples_added": (
                self.calibration_samples_added
            ),

            "calibration_samples_rejected": (
                self.calibration_samples_rejected
            ),

            "calibration_attempts": (
                self.calibration_attempts
            ),

            "calibration_acceptances": (
                self.calibration_acceptances
            ),

            "calibration_rejections": (
                self.calibration_rejections
            ),

            "limbs": limbs,
        }

    # =================================================================
    # Limb validation
    # =================================================================

    def _validate_limb(
        self,
        limb: str,
    ) -> str:
        limb = str(
            limb
        ).strip().lower()

        if limb not in self.controlled_limbs:
            raise ValueError(
                "Limb '{}' is not enabled. "
                "Enabled limbs: {}.".format(
                    limb,
                    ", ".join(
                        self.controlled_limbs
                    ),
                )
            )

        return limb

    # =================================================================
    # Configuration validation
    # =================================================================

    def _validate_configuration(
        self,
    ) -> None:
        if not self.controlled_limbs:
            raise ValueError(
                "At least one controlled limb is required."
            )

        expected_joint_count = (
            self.config.robot_model.number_of_joints
        )

        if (
            self.maximum_measured_joint_step.shape
            != (
                expected_joint_count,
            )
        ):
            raise ValueError(
                "robot_state_control.maximum_measured_joint_step "
                "has incorrect length."
            )

        if np.any(
            self.maximum_measured_joint_step
            <= 0.0
        ):
            raise ValueError(
                "robot_state_control.maximum_measured_joint_step "
                "values must be positive."
            )

        for limb in self.controlled_limbs:
            if limb not in self.human_arm_preprocessors:
                raise ValueError(
                    "Missing HumanArmPreprocessor "
                    "for limb '{}'.".format(
                        limb
                    )
                )

            if limb not in self.optimizers:
                raise ValueError(
                    "Missing OCRAOptimizer "
                    "for limb '{}'.".format(
                        limb
                    )
                )

            preprocessor = (
                self.human_arm_preprocessors[
                    limb
                ]
            )

            optimizer = (
                self.optimizers[
                    limb
                ]
            )

            if preprocessor.limb != limb:
                raise ValueError(
                    "HumanArmPreprocessor for '{}' "
                    "reports limb '{}'.".format(
                        limb,
                        preprocessor.limb,
                    )
                )

            if optimizer.limb != limb:
                raise ValueError(
                    "OCRAOptimizer for '{}' "
                    "reports limb '{}'.".format(
                        limb,
                        optimizer.limb,
                    )
                )

            joint_names = (
                self.config.joint_names(
                    limb
                )
            )

            if (
                len(
                    joint_names
                )
                != expected_joint_count
            ):
                raise ValueError(
                    "Generated {} joint-name count "
                    "does not match robot model."
                    .format(
                        limb
                    )
                )

        if (
            self.runtime_config.robot_state_enabled
            and self.robot_state_receiver is None
        ):
            raise ValueError(
                "runtime.robot_state_enabled=true "
                "requires RobotStateReceiver."
            )

        if (
            not self.runtime_config.robot_state_enabled
            and self.robot_state_config.require_robot_state
        ):
            raise ValueError(
                "robot_state_control.require_robot_state=true "
                "requires runtime.robot_state_enabled=true."
            )

        if self.calibration_config.enabled:
            for limb in self.controlled_limbs:
                if limb not in self.model_calibrations:
                    raise ValueError(
                        "model_calibration.enabled=true requires "
                        "ModelCalibration for limb '{}'."
                        .format(
                            limb
                        )
                    )

        if (
            self.calibration_config.require_before_publish
            and not self.calibration_config.enabled
        ):
            raise ValueError(
                "model_calibration.require_before_publish cannot "
                "be true when calibration is disabled."
            )