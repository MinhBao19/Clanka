from dataclasses import dataclass

import numpy as np

from robotsim.kinematics.types import Pose

from robotsim.kinematics.exceptions import (
    KinematicsValidationError,
)


@dataclass(frozen=True, slots=True)
class JacobianColumn:
    """
    Description of a Jacobian column.

    A scalar joint contributes one column.

    A ball joint contributes three columns.

    A floating joint contributes six columns.
    """

    joint_name: str

    local_dof_index: int

    global_dof_index: int


@dataclass(frozen=True, slots=True)
class JacobianDiagnostics:

    rows: int

    columns: int

    rank: int

    singular_values: tuple[float, ...]

    minimum_singular_value: float

    maximum_singular_value: float

    condition_number: float

    rank_deficient: bool

    full_row_rank: bool


@dataclass(frozen=True, slots=True)
class JacobianResult:

    robot_name: str

    body_name: str

    reference_body: str | None

    tool: Pose

    pose: Pose

    columns: tuple[JacobianColumn, ...]

    linear: np.ndarray

    angular: np.ndarray

    snapshot_time: float

    def __post_init__(self):

        expected_shape = (
            3,
            len(self.columns),
        )

        for name in ("linear", "angular"):

            array = np.asarray(
                getattr(self, name),
                dtype=np.float64,
            )

            if array.shape != expected_shape:

                raise KinematicsValidationError(
                    f"{name} Jacobian must have "
                    f"shape {expected_shape}"
                )

            if not np.all(np.isfinite(array)):

                raise KinematicsValidationError(
                    f"{name} Jacobian contains "
                    "non-finite values"
                )

            # Store the matrix using immutable bytes
            # so callers cannot modify the result.
            array = np.frombuffer(
                array.tobytes(),
                dtype=np.float64,
            ).reshape(expected_shape)

            object.__setattr__(
                self,
                name,
                array,
            )

    @property
    def matrix(self) -> np.ndarray:

        return np.vstack((
            self.linear,
            self.angular,
        ))

    @property
    def shape(self) -> tuple[int, int]:

        return (
            6,
            len(self.columns),
        )

    @property
    def joint_names(self) -> tuple[str, ...]:

        return tuple(
            dict.fromkeys(
                column.joint_name
                for column in self.columns
            )
        )

    @property
    def dof_count(self) -> int:

        return len(self.columns)

    def diagnostics(
        self,
        component: str = "full",
        *,
        tolerance: float | None = None,
    ) -> JacobianDiagnostics:

        matrices = {
            "full": self.matrix,
            "linear": self.linear,
            "angular": self.angular,
        }

        if component not in matrices:

            raise KinematicsValidationError(
                f"Unknown Jacobian component "
                f"'{component}'"
            )

        matrix = matrices[component]

        singular_values = np.linalg.svd(
            matrix,
            compute_uv=False,
        )

        rows, columns = matrix.shape

        maximum = (
            float(singular_values[0])
            if singular_values.size
            else 0.0
        )

        minimum = (
            float(singular_values[-1])
            if singular_values.size
            else 0.0
        )

        if tolerance is None:

            tolerance = (
                max(rows, columns)
                * np.finfo(np.float64).eps
                * maximum
            )

        elif (
            not np.isfinite(tolerance)
            or tolerance < 0
        ):

            raise KinematicsValidationError(
                "Tolerance must be finite "
                "and non-negative"
            )

        rank = int(
            np.count_nonzero(
                singular_values > tolerance
            )
        )

        rank_deficient = (
            rank < min(rows, columns)
        )

        condition_number = (
            maximum / minimum
            if (
                minimum > tolerance
                and not rank_deficient
            )
            else float("inf")
        )

        return JacobianDiagnostics(
            rows=rows,
            columns=columns,
            rank=rank,
            singular_values=tuple(
                float(value)
                for value in singular_values
            ),
            minimum_singular_value=minimum,
            maximum_singular_value=maximum,
            condition_number=condition_number,
            rank_deficient=rank_deficient,
            full_row_rank=(rank == rows),
        )

    def cartesian_velocity(
        self,
        joint_velocity,
    ) -> np.ndarray:

        velocity = np.asarray(
            joint_velocity,
            dtype=np.float64,
        )

        expected_shape = (
            self.dof_count,
        )

        if velocity.shape != expected_shape:

            raise KinematicsValidationError(
                f"Expected joint velocity shape "
                f"{expected_shape}, received "
                f"{velocity.shape}"
            )

        if not np.all(np.isfinite(velocity)):

            raise KinematicsValidationError(
                "Joint velocity contains "
                "non-finite values"
            )

        return self.matrix @ velocity

    def joint_effort(
        self,
        wrench,
    ) -> np.ndarray:
        """
        Map a Cartesian wrench to generalized
        joint efforts using J transpose.

        Wrench ordering:
            [Fx, Fy, Fz, Tx, Ty, Tz]

        The wrench must be expressed in the
        same reference frame as the Jacobian
        and applied at the selected TCP.
        """

        wrench = np.asarray(
            wrench,
            dtype=np.float64,
        )

        if wrench.shape != (6,):

            raise KinematicsValidationError(
                "Cartesian wrench must have "
                "shape (6,)"
            )

        if not np.all(np.isfinite(wrench)):

            raise KinematicsValidationError(
                "Cartesian wrench contains "
                "non-finite values"
            )

        return self.matrix.T @ wrench
