from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from controller.retargeting.retargeting_cost import RetargetingCostBreakdown


FloatArray = NDArray[np.float64]


# =====================================================================
# Result structure
# =====================================================================

@dataclass(frozen=True)
class OptimizationResult:
    """
    Stable project-level result returned by the OCRA optimiser.

    This object deliberately does not depend on scipy.optimize.
    """

    joint_values: FloatArray
    joint_positions: Dict[str, float]

    success: bool
    accepted: bool
    used_fallback: bool

    status: int
    message: str

    iterations: int
    function_evaluations: int
    gradient_evaluations: Optional[int]

    elapsed_seconds: float

    initial_cost: float
    final_cost: float
    cost_reduction: float

    breakdown: RetargetingCostBreakdown

    source_timestamp: Optional[float]
    source_sequence_id: Optional[int]

    optimizer_name: str
    raw_metadata: Dict[str, Any]

    def __post_init__(self) -> None:
        joint_values = np.asarray(self.joint_values, dtype=np.float64)

        if joint_values.ndim != 1:
            raise ValueError(f"joint_values must be one-dimensional, received shape {joint_values.shape}.")

        if joint_values.size == 0:
            raise ValueError("joint_values must not be empty.")

        if not np.all(np.isfinite(joint_values)):
            raise ValueError("joint_values contains NaN or infinite values.")

        if len(self.joint_positions) != joint_values.size:
            raise ValueError(
                f"joint_positions contains {len(self.joint_positions)} entries "
                f"but joint_values contains {joint_values.size}."
            )

        for joint_name, value in self.joint_positions.items():
            if not isinstance(joint_name, str) or not joint_name:
                raise ValueError("joint_positions keys must be non-empty strings.")

            if not np.isfinite(float(value)):
                raise ValueError(f"Joint position '{joint_name}' is non-finite.")

        if not isinstance(self.success, bool):
            raise ValueError("success must be bool.")

        if not isinstance(self.accepted, bool):
            raise ValueError("accepted must be bool.")

        if not isinstance(self.used_fallback, bool):
            raise ValueError("used_fallback must be bool.")

        self._validate_integer(self.status, "status")
        self._validate_non_negative_integer(self.iterations, "iterations")
        self._validate_non_negative_integer(self.function_evaluations, "function_evaluations")

        if self.gradient_evaluations is not None:
            self._validate_non_negative_integer(self.gradient_evaluations, "gradient_evaluations")

        self._validate_finite_scalar(self.elapsed_seconds, "elapsed_seconds")
        self._validate_finite_scalar(self.initial_cost, "initial_cost")
        self._validate_finite_scalar(self.final_cost, "final_cost")
        self._validate_finite_scalar(self.cost_reduction, "cost_reduction")

        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds must be non-negative.")

        if self.initial_cost < 0.0:
            raise ValueError("initial_cost must be non-negative.")

        if self.final_cost < 0.0:
            raise ValueError("final_cost must be non-negative.")

        if not isinstance(self.breakdown, RetargetingCostBreakdown):
            raise ValueError("breakdown must be a RetargetingCostBreakdown.")

        if self.source_timestamp is not None:
            self._validate_finite_scalar(self.source_timestamp, "source_timestamp")

        if self.source_sequence_id is not None:
            self._validate_integer(self.source_sequence_id, "source_sequence_id")

        if not isinstance(self.optimizer_name, str) or not self.optimizer_name.strip():
            raise ValueError("optimizer_name must be a non-empty string.")

        if not isinstance(self.message, str):
            raise ValueError("message must be a string.")

        if not isinstance(self.raw_metadata, dict):
            raise ValueError("raw_metadata must be a dictionary.")

        object.__setattr__(self, "joint_values", joint_values.copy())
        object.__setattr__(
            self,
            "joint_positions",
            {str(name): float(value) for name, value in self.joint_positions.items()},
        )
        object.__setattr__(self, "raw_metadata", dict(self.raw_metadata))

    # =================================================================
    # Convenience properties
    # =================================================================

    @property
    def skeleton_error(self) -> float:
        return float(self.breakdown.skeleton_error)

    @property
    def orientation_error(self) -> float:
        return float(self.breakdown.orientation_error)

    @property
    def end_effector_position(self) -> FloatArray:
        return self.breakdown.forward_kinematics.end_effector_position.copy()

    @property
    def robot_skeleton(self) -> FloatArray:
        return self.breakdown.forward_kinematics.reduced_skeleton.copy()

    # =================================================================
    # Serialisation
    # =================================================================

    def as_dict(
        self,
        include_joint_positions: bool = True,
        include_cost_breakdown: bool = True,
        include_metadata: bool = True,
    ) -> Dict[str, Any]:
        result = {
            "success": self.success,
            "accepted": self.accepted,
            "used_fallback": self.used_fallback,
            "status": int(self.status),
            "message": self.message,
            "optimizer_name": self.optimizer_name,
            "iterations": int(self.iterations),
            "function_evaluations": int(self.function_evaluations),
            "gradient_evaluations": (
                None if self.gradient_evaluations is None else int(self.gradient_evaluations)
            ),
            "elapsed_seconds": float(self.elapsed_seconds),
            "initial_cost": float(self.initial_cost),
            "final_cost": float(self.final_cost),
            "cost_reduction": float(self.cost_reduction),
            "skeleton_error": float(self.skeleton_error),
            "orientation_error": float(self.orientation_error),
            "joint_values": self.joint_values.astype(float).tolist(),
            "end_effector_position": self.end_effector_position.astype(float).tolist(),
            "source_timestamp": (
                None if self.source_timestamp is None else float(self.source_timestamp)
            ),
            "source_sequence_id": (
                None if self.source_sequence_id is None else int(self.source_sequence_id)
            ),
        }

        if include_joint_positions:
            result["joint_positions"] = dict(self.joint_positions)

        if include_cost_breakdown:
            result["cost_breakdown"] = self.breakdown.as_dict()

        if include_metadata:
            result["raw_metadata"] = make_json_serializable(self.raw_metadata)

        return result

    # =================================================================
    # Validation helpers
    # =================================================================

    @staticmethod
    def _validate_integer(value: int, name: str) -> None:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, not bool.")

        if int(value) != value:
            raise ValueError(f"{name} must contain an integer value.")

    @staticmethod
    def _validate_non_negative_integer(value: int, name: str) -> None:
        OptimizationResult._validate_integer(value, name)

        if value < 0:
            raise ValueError(f"{name} must be non-negative.")

    @staticmethod
    def _validate_finite_scalar(value: float, name: str) -> None:
        if not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")


# =====================================================================
# Builder
# =====================================================================

def build_optimization_result(
    robot_joint_names: Tuple[str, ...],
    joint_values: ArrayLike,
    success: bool,
    accepted: bool,
    used_fallback: bool,
    status: int,
    message: str,
    iterations: int,
    function_evaluations: int,
    gradient_evaluations: Optional[int],
    elapsed_seconds: float,
    initial_cost: float,
    breakdown: RetargetingCostBreakdown,
    source_timestamp: Optional[float],
    source_sequence_id: Optional[int],
    optimizer_name: str,
    raw_metadata: Optional[Mapping[str, Any]] = None,
) -> OptimizationResult:
    """
    Build a validated OptimizationResult.
    """

    names = tuple(robot_joint_names)
    q = np.asarray(joint_values, dtype=np.float64)

    if q.ndim != 1:
        raise ValueError(f"joint_values must be one-dimensional, received shape {q.shape}.")

    if len(names) != q.size:
        raise ValueError(
            f"robot_joint_names contains {len(names)} entries but joint_values contains {q.size}."
        )

    if len(set(names)) != len(names):
        raise ValueError("robot_joint_names must be unique.")

    if not np.all(np.isfinite(q)):
        raise ValueError("joint_values contains NaN or infinite values.")

    joint_positions = {
        name: float(value)
        for name, value in zip(names, q)
    }

    final_cost = float(breakdown.total_cost)
    initial_cost = float(initial_cost)

    metadata = {} if raw_metadata is None else dict(raw_metadata)

    return OptimizationResult(
        joint_values=q,
        joint_positions=joint_positions,
        success=bool(success),
        accepted=bool(accepted),
        used_fallback=bool(used_fallback),
        status=int(status),
        message=str(message),
        iterations=int(iterations),
        function_evaluations=int(function_evaluations),
        gradient_evaluations=(
            None if gradient_evaluations is None else int(gradient_evaluations)
        ),
        elapsed_seconds=float(elapsed_seconds),
        initial_cost=initial_cost,
        final_cost=final_cost,
        cost_reduction=float(initial_cost - final_cost),
        breakdown=breakdown,
        source_timestamp=(
            None if source_timestamp is None else float(source_timestamp)
        ),
        source_sequence_id=(
            None if source_sequence_id is None else int(source_sequence_id)
        ),
        optimizer_name=str(optimizer_name),
        raw_metadata=metadata,
    )


# =====================================================================
# JSON conversion
# =====================================================================

def make_json_serializable(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, (str, bool, int, float)):
        return value

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Mapping):
        return {
            str(key): make_json_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_serializable(item)
            for item in value
        ]

    return str(value)