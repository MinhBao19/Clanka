from collections.abc import Mapping, Sequence
from numbers import Real
from time import perf_counter

import numpy as np

from robotsim.kinematics.backend import (
    KinematicsContext,
)

from robotsim.kinematics.types import (
    Pose,
)

from robotsim.kinematics.transforms import (
    orientation_error,
)

from robotsim.kinematics.inverse import (
    IKMode,
    IKOptions,
    IKStatus,
    IKIteration,
    IKResult,
)

from robotsim.kinematics.exceptions import (
    InvalidConfigurationError,
    KinematicsValidationError,
)


class DampedLeastSquaresSolver:

    @staticmethod
    def _resolve_joints(
        context: KinematicsContext,
        joint_names: Sequence[str] | None,
    ) -> tuple[str, ...]:

        if joint_names is None:

            names = tuple(
                name
                for name in context.joint_names
                if context.get_joint_info(name).is_scalar
            )

        else:

            if isinstance(joint_names, (str, bytes)):

                raise InvalidConfigurationError(
                    "joint_names must be a sequence"
                )

            names = tuple(joint_names)

        if not names:

            raise InvalidConfigurationError(
                "At least one scalar joint is required"
            )

        if any(
            not isinstance(name, str)
            for name in names
        ):

            raise InvalidConfigurationError(
                "Joint names must be strings"
            )

        if len(set(names)) != len(names):

            raise InvalidConfigurationError(
                "Duplicate joint names are not permitted"
            )

        for name in names:

            joint = context.get_joint_info(name)

            if not joint.is_scalar:

                raise InvalidConfigurationError(
                    f"Joint '{name}' is not scalar. "
                    "Multi-DOF IK is not yet supported."
                )

        return names

    @staticmethod
    def _get_bounds(
        context: KinematicsContext,
        names: tuple[str, ...],
    ) -> tuple[np.ndarray, np.ndarray]:

        lower = np.full(
            len(names),
            -np.inf,
            dtype=np.float64,
        )

        upper = np.full(
            len(names),
            np.inf,
            dtype=np.float64,
        )

        for index, name in enumerate(names):

            joint = context.get_joint_info(name)

            if (
                joint.limited
                and joint.position_range is not None
            ):

                lower[index], upper[index] = (
                    joint.position_range
                )

        return lower, upper

    @staticmethod
    def _initial_configuration(
        context: KinematicsContext,
        names: tuple[str, ...],
        initial_positions: Mapping[str, float] | None,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> np.ndarray:

        captured = context.get_joint_positions()

        values = np.array(
            [
                float(captured[name])
                for name in names
            ],
            dtype=np.float64,
        )

        if initial_positions is not None:

            if not isinstance(
                initial_positions,
                Mapping,
            ):

                raise InvalidConfigurationError(
                    "Initial positions must be a mapping"
                )

            indices = {
                name: index
                for index, name in enumerate(names)
            }

            for name, value in initial_positions.items():

                if name not in indices:

                    raise InvalidConfigurationError(
                        f"Joint '{name}' is not selected for IK"
                    )

                if (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, Real)
                    or not np.isfinite(value)
                ):

                    raise InvalidConfigurationError(
                        f"Invalid initial value for '{name}'"
                    )

                index = indices[name]

                if not lower[index] <= value <= upper[index]:

                    raise InvalidConfigurationError(
                        f"Initial value for '{name}' "
                        "is outside its joint limits"
                    )

                values[index] = float(value)

        if not np.all(np.isfinite(values)):

            raise InvalidConfigurationError(
                "Captured joint positions are not finite"
            )

        # Measured simulation positions may slightly
        # exceed their nominal limits due to constraint
        # compliance. Project the captured seed.
        return np.clip(
            values,
            lower,
            upper,
        )

    @staticmethod
    def _configuration(
        names: tuple[str, ...],
        values: np.ndarray,
    ) -> dict[str, float]:

        return {
            name: float(value)
            for name, value in zip(names, values)
        }

    @staticmethod
    def _error(
        current: Pose,
        target: Pose,
        options: IKOptions,
    ) -> tuple[np.ndarray, float, float]:

        position = (
            np.asarray(target.position)
            - np.asarray(current.position)
        )

        orientation = orientation_error(
            current,
            target,
        )

        position_norm = float(
            np.linalg.norm(position)
        )

        orientation_norm = float(
            np.linalg.norm(orientation)
        )

        if options.mode == IKMode.POSITION:

            error = (
                options.position_weight
                * position
            )

        elif options.mode == IKMode.ORIENTATION:

            error = (
                options.orientation_weight
                * orientation
            )

        else:

            error = np.concatenate((
                options.position_weight * position,
                options.orientation_weight * orientation,
            ))

        return (
            error,
            position_norm,
            orientation_norm,
        )

    @staticmethod
    def _weighted_jacobian(
        jacobian,
        options: IKOptions,
    ) -> np.ndarray:

        if options.mode == IKMode.POSITION:

            return (
                options.position_weight
                * jacobian.linear
            )

        if options.mode == IKMode.ORIENTATION:

            return (
                options.orientation_weight
                * jacobian.angular
            )

        return np.vstack((
            options.position_weight * jacobian.linear,
            options.orientation_weight * jacobian.angular,
        ))

    @staticmethod
    def _converged(
        position_error: float,
        orientation_error_value: float,
        options: IKOptions,
    ) -> bool:

        position_ok = (
            position_error
            <= options.position_tolerance
        )

        orientation_ok = (
            orientation_error_value
            <= options.orientation_tolerance
        )

        if options.mode == IKMode.POSITION:

            return position_ok

        if options.mode == IKMode.ORIENTATION:

            return orientation_ok

        return position_ok and orientation_ok

    @staticmethod
    def _joint_update(
        jacobian: np.ndarray,
        error: np.ndarray,
        damping: float,
    ) -> np.ndarray:

        # SVD implementation of damped least squares.
        #
        # J = U S V^T
        #
        # J_dls = V diag(s / (s^2 + lambda^2)) U^T

        u, singular_values, vt = np.linalg.svd(
            jacobian,
            full_matrices=False,
        )

        gains = (
            singular_values
            / (
                singular_values ** 2
                + damping ** 2
            )
        )

        return (
            vt.T
            @ (
                gains
                * (u.T @ error)
            )
        )

    def solve(
        self,
        context: KinematicsContext,
        body: str,
        target: Pose,
        *,
        joint_names: Sequence[str] | None = None,
        initial_positions: Mapping[str, float] | None = None,
        reference_body: str | None = None,
        tool: Pose | None = None,
        options: IKOptions | None = None,
    ) -> IKResult:

        start = perf_counter()

        if not isinstance(target, Pose):

            raise KinematicsValidationError(
                "IK target must be a Pose"
            )

        if options is None:

            options = IKOptions()

        elif not isinstance(options, IKOptions):

            raise KinematicsValidationError(
                "options must be an IKOptions instance"
            )

        if tool is None:

            tool = Pose.identity()

        elif not isinstance(tool, Pose):

            raise KinematicsValidationError(
                "Tool offset must be a Pose"
            )

        names = self._resolve_joints(
            context,
            joint_names,
        )

        lower, upper = self._get_bounds(
            context,
            names,
        )

        q = self._initial_configuration(
            context,
            names,
            initial_positions,
            lower,
            upper,
        )

        history = []

        status = IKStatus.MAX_ITERATIONS

        iterations = 0

        previous_step = 0.0

        for iteration in range(
            options.max_iterations + 1
        ):

            iterations = iteration

            configuration = self._configuration(
                names,
                q,
            )

            jacobian = context.jacobian(
                body,
                configuration,
                joint_names=names,
                reference_body=reference_body,
                tool=tool,
                enforce_limits=True,
            )

            achieved = jacobian.pose

            (
                error,
                position_norm,
                orientation_norm,
            ) = self._error(
                achieved,
                target,
                options,
            )

            weighted_norm = float(
                np.linalg.norm(error)
            )

            history.append(
                IKIteration(
                    iteration=iteration,
                    position_error=position_norm,
                    orientation_error=orientation_norm,
                    weighted_error=weighted_norm,
                    step_norm=previous_step,
                )
            )

            if self._converged(
                position_norm,
                orientation_norm,
                options,
            ):

                status = IKStatus.CONVERGED

                break

            if iteration == options.max_iterations:

                break

            matrix = self._weighted_jacobian(
                jacobian,
                options,
            )

            delta = self._joint_update(
                matrix,
                error,
                options.damping,
            )

            # Recalculate the update after removing
            # coordinates blocked by active bounds.
            free = np.ones(
                len(names),
                dtype=bool,
            )

            for _ in range(len(names)):

                blocked = free & (
                    (
                        (q <= lower + 1e-10)
                        & (delta < 0.0)
                    )
                    |
                    (
                        (q >= upper - 1e-10)
                        & (delta > 0.0)
                    )
                )

                if not np.any(blocked):

                    break

                free[blocked] = False

                delta[:] = 0.0

                if not np.any(free):

                    break

                delta[free] = self._joint_update(
                    matrix[:, free],
                    error,
                    options.damping,
                )

            largest_step = float(
                np.max(np.abs(delta))
            )

            if largest_step > options.max_joint_step:

                delta *= (
                    options.max_joint_step
                    / largest_step
                )

            if (
                np.linalg.norm(delta)
                < options.minimum_step
            ):

                status = IKStatus.STALLED

                break

            accepted = False

            scale = 1.0

            for _ in range(
                options.max_backtracking_steps
            ):

                candidate = np.clip(
                    q + scale * delta,
                    lower,
                    upper,
                )

                step_norm = float(
                    np.linalg.norm(candidate - q)
                )

                if step_norm < options.minimum_step:

                    break

                candidate_pose = context.forward(
                    body,
                    self._configuration(
                        names,
                        candidate,
                    ),
                    reference_body=reference_body,
                    tool=tool,
                    enforce_limits=True,
                ).pose

                candidate_error, _, _ = self._error(
                    candidate_pose,
                    target,
                    options,
                )

                candidate_norm = float(
                    np.linalg.norm(candidate_error)
                )

                if candidate_norm < weighted_norm:

                    q = candidate

                    previous_step = step_norm

                    accepted = True

                    break

                scale *= 0.5

            if not accepted:

                status = IKStatus.STALLED

                break

        return IKResult(
            robot_name=context.robot_name,
            body_name=body,
            reference_body=reference_body,
            status=status,
            mode=options.mode,
            target=target,
            achieved=achieved,
            tool=tool,
            joint_positions=self._configuration(
                names,
                q,
            ),
            iterations=iterations,
            position_error=position_norm,
            orientation_error=orientation_norm,
            weighted_error=weighted_norm,
            elapsed_seconds=(
                perf_counter() - start
            ),
            snapshot_time=context.snapshot_time,
            history=tuple(history),
        )
