from __future__ import annotations

from time import perf_counter
from typing import Any, Dict, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

try:
    from scipy.optimize import OptimizeResult, minimize
except ImportError as error:
    raise ImportError(
        "controller.retargeting.ocra_optimizer requires SciPy. "
        "Install it with: pip install scipy"
    ) from error

from controller.controller_config import ControllerConfig
from controller.retargeting.baxter_arm_model import BaxterArmModel
from controller.retargeting.human_arm_preprocessor import ProcessedHumanArm
from controller.retargeting.optimization_result import (
    OptimizationResult,
    build_optimization_result,
)
from controller.retargeting.retargeting_cost import (
    RetargetingCost,
    RetargetingCostBreakdown,
)


FloatArray = NDArray[np.float64]


class _OptimizationDeadlineExceeded(RuntimeError):
    """Abort an OCRA solve once its configured wall-time budget expires."""


class OCRAOptimizer:
    """
    Stateful bounded numerical optimiser for one Baxter limb.

    One OCRAOptimizer instance belongs to exactly one robot arm.

    For dual-arm control, create:

        left_optimizer
        right_optimizer

    Each optimiser maintains its own:

        previous solution
        fallback state
        failure count
        warm start

    This prevents temporal state from one arm affecting the other.
    """

    def __init__(
        self,
        config: ControllerConfig,
        robot_model: BaxterArmModel,
        cost_function: RetargetingCost,
    ) -> None:
        self.config = config

        self.optimizer_config = config.optimizer
        self.acceptance_config = config.acceptance
        self.fallback_config = config.fallback

        self.robot_model = robot_model
        self.cost_function = cost_function

        self.limb = self.robot_model.limb

        if self.limb not in config.controlled_limbs:
            raise ValueError(
                "OCRA optimizer limb '{}' is not enabled. "
                "Enabled limbs: {}.".format(
                    self.limb,
                    ", ".join(config.controlled_limbs),
                )
            )

        if self.cost_function.robot_model is not self.robot_model:
            raise ValueError(
                "OCRAOptimizer and RetargetingCost must use "
                "the same BaxterArmModel instance."
            )

        self._bounds = tuple(
            zip(
                self.robot_model.lower_bounds,
                self.robot_model.upper_bounds,
            )
        )

        self._maximum_output_joint_step = np.asarray(
            self.acceptance_config.maximum_output_joint_step,
            dtype=np.float64,
        ).copy()

        self._initial_joint_values = np.asarray(
            config.limb_profile(
                self.limb
            ).initial_joint_values,
            dtype=np.float64,
        ).copy()

        self._previous_solution: Optional[FloatArray] = None
        self._last_result: Optional[OptimizationResult] = None

        self._successful_solutions = 0
        self._rejected_solutions = 0
        self._consecutive_failures = 0

        self._validate_config()

    # =================================================================
    # State
    # =================================================================

    @property
    def previous_solution(
        self,
    ) -> Optional[FloatArray]:
        if self._previous_solution is None:
            return None

        return self._previous_solution.copy()

    @property
    def last_result(
        self,
    ) -> Optional[OptimizationResult]:
        return self._last_result

    @property
    def successful_solutions(
        self,
    ) -> int:
        return self._successful_solutions

    @property
    def rejected_solutions(
        self,
    ) -> int:
        return self._rejected_solutions

    @property
    def consecutive_failures(
        self,
    ) -> int:
        return self._consecutive_failures

    # =================================================================
    # State control
    # =================================================================

    def reset(
        self,
        joint_values: Optional[ArrayLike] = None,
    ) -> None:
        """
        Reset temporal optimiser state.

        If joint_values is supplied, use that measured robot state as
        the next warm start.
        """

        if joint_values is None:
            self._previous_solution = None

        else:
            q = self.robot_model.as_joint_vector(
                joint_values
            )

            q = self.robot_model.clamp_joint_values(
                q
            )

            self.robot_model.validate_joint_values(
                q
            )

            self._previous_solution = (
                q.copy()
            )

        self._last_result = None
        self._consecutive_failures = 0

    def set_previous_solution(
        self,
        joint_values: ArrayLike,
    ) -> None:
        """
        Replace the warm-start state with an external robot joint state.
        """

        q = self.robot_model.as_joint_vector(
            joint_values
        )

        q = self.robot_model.clamp_joint_values(
            q
        )

        self.robot_model.validate_joint_values(
            q
        )

        self._previous_solution = (
            q.copy()
        )

    # =================================================================
    # Optimisation
    # =================================================================

    def solve(
        self,
        human_arm: ProcessedHumanArm,
        desired_hand_rotation: Optional[
            ArrayLike
        ] = None,
    ) -> OptimizationResult:
        """
        Solve one retargeting frame for this optimiser's limb.
        """

        if not isinstance(
            human_arm,
            ProcessedHumanArm,
        ):
            raise TypeError(
                "human_arm must be a ProcessedHumanArm."
            )

        if human_arm.limb != self.limb:
            raise ValueError(
                "Human arm limb '{}' does not match "
                "OCRA optimizer limb '{}'.".format(
                    human_arm.limb,
                    self.limb,
                )
            )

        return self.solve_skeleton(
            human_skeleton=human_arm.points,
            desired_hand_rotation=desired_hand_rotation,
            source_timestamp=human_arm.timestamp,
            source_sequence_id=human_arm.sequence_id,
        )

    def solve_skeleton(
        self,
        human_skeleton: ArrayLike,
        desired_hand_rotation: Optional[
            ArrayLike
        ] = None,
        source_timestamp: Optional[
            float
        ] = None,
        source_sequence_id: Optional[
            int
        ] = None,
    ) -> OptimizationResult:
        """
        Solve one human-arm target.

        The previous accepted solution for this limb is used as the
        initial guess when available.
        """

        human_chain = self._as_skeleton(
            human_skeleton
        )

        initial_q = self._select_initial_guess()

        previous_q = (
            None
            if self._previous_solution is None
            else self._previous_solution.copy()
        )

        initial_breakdown = self.cost_function.evaluate(
            joint_values=initial_q,
            human_skeleton=human_chain,
            previous_joint_values=previous_q,
            desired_hand_rotation=desired_hand_rotation,
        )

        start_time = perf_counter()
        evaluations = 0
        deadline_exceeded = False

        def timed_objective(q, *args):
            nonlocal evaluations
            # Unlike a post-solve acceptance check, this aborts further
            # SciPy objective evaluations after the time budget expires.
            if perf_counter() - start_time > self.optimizer_config.maximum_runtime_seconds:
                raise _OptimizationDeadlineExceeded()
            evaluations += 1
            return self.cost_function.objective(q, *args)

        try:
            scipy_result = minimize(
                fun=timed_objective,
                x0=initial_q,
                args=(human_chain, previous_q, desired_hand_rotation),
                method=self.optimizer_config.method,
                bounds=self._bounds,
                options=self._build_optimizer_options(),
            )
        except _OptimizationDeadlineExceeded:
            deadline_exceeded = True
            scipy_result = OptimizeResult(
                x=initial_q.copy(),
                success=False,
                status=-2,
                message="OCRA optimisation exceeded maximum_runtime_seconds",
                nit=0,
                nfev=evaluations,
                njev=0,
            )

        elapsed_seconds = perf_counter() - start_time

        candidate_q, candidate_valid = self._extract_candidate(
            scipy_result, initial_q,
        )
        if deadline_exceeded:
            candidate_valid = False

        candidate_breakdown = (
            self.cost_function.evaluate(
                joint_values=candidate_q,
                human_skeleton=human_chain,
                previous_joint_values=previous_q,
                desired_hand_rotation=desired_hand_rotation,
            )
        )

        accepted, rejection_reasons = (
            self._accept_solution(
                scipy_result=scipy_result,
                elapsed_seconds=elapsed_seconds,
                initial_breakdown=initial_breakdown,
                candidate_breakdown=candidate_breakdown,
                candidate_q=candidate_q,
                previous_q=previous_q,
                candidate_valid=candidate_valid,
                deadline_exceeded=deadline_exceeded,
            )
        )

        if accepted:
            output_q = candidate_q.copy()
            output_breakdown = candidate_breakdown

            used_fallback = False

            self._previous_solution = (
                output_q.copy()
            )

            self._successful_solutions += 1
            self._consecutive_failures = 0

        else:
            output_q = (
                self._fallback_joint_values()
            )

            output_breakdown = (
                self.cost_function.evaluate(
                    joint_values=output_q,
                    human_skeleton=human_chain,
                    previous_joint_values=previous_q,
                    desired_hand_rotation=desired_hand_rotation,
                )
            )

            used_fallback = True

            self._rejected_solutions += 1
            self._consecutive_failures += 1

            self._apply_failure_reset_if_required()

        message = self._build_result_message(
            scipy_result,
            rejection_reasons,
        )

        metadata = self._build_metadata(
            scipy_result=scipy_result,
            rejection_reasons=rejection_reasons,
            candidate_q=candidate_q,
            output_q=output_q,
            candidate_breakdown=candidate_breakdown,
            output_breakdown=output_breakdown,
        )

        metadata["limb"] = self.limb

        result = build_optimization_result(
            robot_joint_names=(
                self.robot_model.joint_names
            ),
            joint_values=output_q,

            success=bool(
                getattr(
                    scipy_result,
                    "success",
                    False,
                )
            ),

            accepted=accepted,
            used_fallback=used_fallback,

            status=int(
                getattr(
                    scipy_result,
                    "status",
                    -1,
                )
            ),

            message=message,

            iterations=int(
                getattr(
                    scipy_result,
                    "nit",
                    0,
                )
            ),

            function_evaluations=int(
                getattr(
                    scipy_result,
                    "nfev",
                    0,
                )
            ),

            gradient_evaluations=(
                self._optional_integer_attribute(
                    scipy_result,
                    "njev",
                )
            ),

            elapsed_seconds=elapsed_seconds,

            initial_cost=(
                initial_breakdown.total_cost
            ),

            breakdown=output_breakdown,

            source_timestamp=source_timestamp,
            source_sequence_id=source_sequence_id,

            optimizer_name=(
                self.optimizer_config.method
            ),

            raw_metadata=metadata,
        )

        self._last_result = result

        return result

    # =================================================================
    # Initial guess
    # =================================================================

    def _select_initial_guess(
        self,
    ) -> FloatArray:
        if self._previous_solution is not None:
            return (
                self._previous_solution.copy()
            )

        return (
            self._initial_joint_values.copy()
        )

    # =================================================================
    # Candidate extraction
    # =================================================================

    def _extract_candidate(
        self,
        scipy_result: OptimizeResult,
        initial_q: FloatArray,
    ) -> tuple[FloatArray, bool]:
        raw_candidate = getattr(
            scipy_result,
            "x",
            None,
        )

        if raw_candidate is None:
            return initial_q.copy(), False

        candidate = np.asarray(
            raw_candidate,
            dtype=np.float64,
        )

        if candidate.shape != (self.robot_model.number_of_joints,):
            return initial_q.copy(), False

        if not np.all(np.isfinite(candidate)):
            return initial_q.copy(), False

        # L-BFGS-B is bounded. A materially out-of-bounds result is a
        # solver failure, not a successful candidate that may be hidden
        # by silently clamping it.
        if np.any(candidate < self.robot_model.lower_bounds - 1e-8) or np.any(
            candidate > self.robot_model.upper_bounds + 1e-8
        ):
            return initial_q.copy(), False

        return self.robot_model.clamp_joint_values(candidate), True

    # =================================================================
    # Acceptance
    # =================================================================

    def _accept_solution(
        self,
        scipy_result: OptimizeResult,
        elapsed_seconds: float,
        initial_breakdown: RetargetingCostBreakdown,
        candidate_breakdown: RetargetingCostBreakdown,
        candidate_q: FloatArray,
        previous_q: Optional[FloatArray],
        candidate_valid: bool,
        deadline_exceeded: bool = False,
    ) -> tuple[
        bool,
        list[str],
    ]:
        reasons: list[str] = []

        if deadline_exceeded:
            reasons.append("optimisation wall-time deadline exceeded")
        if not candidate_valid and not deadline_exceeded:
            reasons.append("optimizer returned invalid or missing joint vector")

        optimizer_success = bool(
            getattr(
                scipy_result,
                "success",
                False,
            )
        )

        if (
            self.optimizer_config.require_optimizer_success
            and not optimizer_success
        ):
            reasons.append(
                "optimizer did not report success"
            )

        if not np.all(
            np.isfinite(candidate_q)
        ):
            reasons.append(
                "candidate joint vector is non-finite"
            )

        if not np.isfinite(
            candidate_breakdown.total_cost
        ):
            reasons.append(
                "candidate cost is non-finite"
            )

        if (
            candidate_breakdown.total_cost
            > self.acceptance_config.maximum_cost
        ):
            reasons.append(
                "cost {:.6f} exceeds {:.6f}".format(
                    candidate_breakdown.total_cost,
                    self.acceptance_config.maximum_cost,
                )
            )

        if (
            candidate_breakdown.skeleton_error
            > self.acceptance_config.maximum_skeleton_error
        ):
            reasons.append(
                "skeleton error {:.6f} exceeds {:.6f}".format(
                    candidate_breakdown.skeleton_error,
                    self.acceptance_config.maximum_skeleton_error,
                )
            )

        if (
            elapsed_seconds
            > self.optimizer_config.maximum_runtime_seconds
        ):
            reasons.append(
                "runtime {:.6f}s exceeds {:.6f}s".format(
                    elapsed_seconds,
                    self.optimizer_config.maximum_runtime_seconds,
                )
            )

        if self.optimizer_config.require_cost_improvement:
            allowed_cost = (
                initial_breakdown.total_cost
                + self.optimizer_config.cost_improvement_tolerance
            )

            if (
                candidate_breakdown.total_cost
                > allowed_cost
            ):
                reasons.append(
                    "cost increased from {:.6f} to {:.6f}".format(
                        initial_breakdown.total_cost,
                        candidate_breakdown.total_cost,
                    )
                )

        check_step = (
            previous_q is not None
            or self.acceptance_config.apply_step_check_to_first_frame
        )

        if check_step:
            reference_q = (
                self._initial_joint_values
                if previous_q is None
                else previous_q
            )

            step = np.abs(
                candidate_q
                - reference_q
            )

            excessive = (
                step
                > self._maximum_output_joint_step
            )

            if np.any(
                excessive
            ):
                names = [
                    self.robot_model.joint_names[index]
                    for index
                    in np.flatnonzero(
                        excessive
                    )
                ]

                reasons.append(
                    "output joint step exceeded limit for "
                    + ", ".join(names)
                )

        return (
            not reasons,
            reasons,
        )

    # =================================================================
    # Fallback
    # =================================================================

    def _fallback_joint_values(
        self,
    ) -> FloatArray:
        if self.fallback_config.mode == "previous":
            if self._previous_solution is not None:
                return (
                    self._previous_solution.copy()
                )

            return (
                self._initial_joint_values.copy()
            )

        if self.fallback_config.mode == "initial":
            return (
                self._initial_joint_values.copy()
            )

        raise RuntimeError(
            "Unsupported fallback mode '{}'.".format(
                self.fallback_config.mode
            )
        )

    def _apply_failure_reset_if_required(
        self,
    ) -> None:
        reset_after = (
            self.fallback_config
            .reset_after_consecutive_failures
        )

        if reset_after <= 0:
            return

        if (
            self._consecutive_failures
            < reset_after
        ):
            return

        self._previous_solution = (
            self._initial_joint_values.copy()
        )

        self._consecutive_failures = 0

    # =================================================================
    # SciPy options
    # =================================================================

    def _build_optimizer_options(
        self,
    ) -> Dict[str, Any]:
        """
        Build SciPy options entirely from controller.yaml.
        """

        options: Dict[str, Any] = {
            "maxiter": (
                self.optimizer_config.maximum_iterations
            ),

            "maxfun": (
                self.optimizer_config.maximum_function_evaluations
            ),

            "ftol": (
                self.optimizer_config.function_tolerance
            ),

            "gtol": (
                self.optimizer_config.gradient_tolerance
            ),

            # With jac=None, SciPy L-BFGS-B uses 'eps' (absolute step).
            # 'finite_diff_rel_step' would be ignored here.
            "eps": self.optimizer_config.finite_difference_step,
        }

        options.update(
            self.optimizer_config.options
        )

        return options

    # =================================================================
    # Result metadata
    # =================================================================

    def _build_metadata(
        self,
        scipy_result: OptimizeResult,
        rejection_reasons: Sequence[str],
        candidate_q: FloatArray,
        output_q: FloatArray,
        candidate_breakdown: RetargetingCostBreakdown,
        output_breakdown: RetargetingCostBreakdown,
    ) -> Dict[str, Any]:
        return {
            "limb": self.limb,

            "rejection_reasons": list(
                rejection_reasons
            ),

            "candidate_joint_values": (
                candidate_q.copy()
            ),

            "output_joint_values": (
                output_q.copy()
            ),

            "candidate_cost": float(
                candidate_breakdown.total_cost
            ),

            "output_cost": float(
                output_breakdown.total_cost
            ),

            "candidate_skeleton_error": float(
                candidate_breakdown.skeleton_error
            ),

            "output_skeleton_error": float(
                output_breakdown.skeleton_error
            ),

            "optimizer_success": bool(
                getattr(
                    scipy_result,
                    "success",
                    False,
                )
            ),

            "optimizer_status": int(
                getattr(
                    scipy_result,
                    "status",
                    -1,
                )
            ),

            "optimizer_iterations": int(
                getattr(
                    scipy_result,
                    "nit",
                    0,
                )
            ),

            "optimizer_function_evaluations": int(
                getattr(
                    scipy_result,
                    "nfev",
                    0,
                )
            ),

            "consecutive_failures": int(
                self._consecutive_failures
            ),
        }

    @staticmethod
    def _build_result_message(
        scipy_result: OptimizeResult,
        rejection_reasons: Sequence[str],
    ) -> str:
        optimizer_message = str(
            getattr(
                scipy_result,
                "message",
                "",
            )
        ).strip()

        if not rejection_reasons:
            return optimizer_message

        rejection_message = "; ".join(
            rejection_reasons
        )

        if optimizer_message:
            return (
                "{} Rejected: {}.".format(
                    optimizer_message,
                    rejection_message,
                )
            )

        return (
            "Rejected: {}.".format(
                rejection_message
            )
        )

    # =================================================================
    # Validation
    # =================================================================

    def _validate_config(
        self,
    ) -> None:
        if (
            self.optimizer_config.method
            != "L-BFGS-B"
        ):
            raise ValueError(
                "The current OCRA optimiser implementation requires "
                "optimizer.method='L-BFGS-B'."
            )

        if (
            self._maximum_output_joint_step.shape
            != (
                self.robot_model.number_of_joints,
            )
        ):
            raise ValueError(
                "acceptance.maximum_output_joint_step "
                "has incorrect length."
            )

        if np.any(
            self._maximum_output_joint_step
            <= 0.0
        ):
            raise ValueError(
                "acceptance.maximum_output_joint_step "
                "values must be positive."
            )

        if (
            self._initial_joint_values.shape
            != (
                self.robot_model.number_of_joints,
            )
        ):
            raise ValueError(
                "Initial joint configuration has "
                "incorrect length."
            )

        self.robot_model.validate_joint_values(
            self._initial_joint_values
        )

        if self.fallback_config.mode not in {
            "previous",
            "initial",
        }:
            raise ValueError(
                "fallback.mode must be "
                "'previous' or 'initial'."
            )

    # =================================================================
    # Conversion
    # =================================================================

    @staticmethod
    def _as_skeleton(
        value: ArrayLike,
    ) -> FloatArray:
        skeleton = np.asarray(
            value,
            dtype=np.float64,
        )

        if (
            skeleton.ndim != 2
            or skeleton.shape[1] != 3
            or skeleton.shape[0] < 3
        ):
            raise ValueError(
                "human_skeleton must have shape "
                "(N, 3), N >= 3. Received {}."
                .format(
                    skeleton.shape
                )
            )

        if not np.all(
            np.isfinite(
                skeleton
            )
        ):
            raise ValueError(
                "human_skeleton contains NaN "
                "or infinite values."
            )

        return skeleton

    @staticmethod
    def _optional_integer_attribute(
        result: OptimizeResult,
        name: str,
    ) -> Optional[int]:
        value = getattr(
            result,
            name,
            None,
        )

        if value is None:
            return None

        try:
            return int(
                value
            )

        except (
            TypeError,
            ValueError,
            OverflowError,
        ):
            return None