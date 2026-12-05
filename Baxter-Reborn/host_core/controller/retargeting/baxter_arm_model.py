"""
Lightweight Baxter arm kinematics for host-side motion retargeting.

This module provides:

- Baxter left/right arm joint names;
- configurable joint limits;
- seven-joint forward kinematics;
- positions of the robot joint-frame origins;
- a reduced shoulder-elbow-wrist-hand skeleton;
- optional calibration from the custom model frame into the measured
  Baxter/Gazebo frame;
- end-effector position and orientation.

The implementation uses NumPy only and has no ROS dependency.

Coordinate frames
-----------------

The raw custom model produces positions in its own DH/base frame.

A measured-state calibration may provide a rigid transform:

    p_measured = R_model_to_measured @ p_model + t_model_to_measured

The calibrated reduced skeleton is returned through:

    result.reduced_skeleton

The original uncalibrated custom-model skeleton remains available through:

    result.raw_reduced_skeleton

This distinction is important because calibration collection must compare:

    raw custom-model points
        against
    measured Baxter points

without applying the current calibration twice.

Kinematic convention
--------------------

The implementation uses the standard Denavit-Hartenberg transformation:

    T_i = RotZ(theta_i) TransZ(d_i) TransX(a_i) RotX(alpha_i)

For each joint:

    theta_i = q_i + theta_offset_i

The default geometric values are approximate Baxter DH parameters. They
should be validated against Baxter's URDF or existing ROS kinematics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Dict,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]

_NUMBER_OF_JOINTS = 7
_NUMBER_OF_JOINT_ORIGINS = 8

_EPSILON = 1.0e-12


@dataclass(frozen=True)
class DHParameter:
    """
    One standard Denavit-Hartenberg parameter row.

    Attributes:
        a:
            Link length along the local x-axis, in metres.

        alpha:
            Link twist around the local x-axis, in radians.

        d:
            Offset along the previous z-axis, in metres.

        theta_offset:
            Constant joint-angle offset, in radians.
    """

    a: float
    alpha: float
    d: float
    theta_offset: float = 0.0

    def __post_init__(self) -> None:
        values = np.asarray(
            [
                self.a,
                self.alpha,
                self.d,
                self.theta_offset,
            ],
            dtype=np.float64,
        )

        if not np.all(
            np.isfinite(values)
        ):
            raise ValueError(
                "DH parameters must be finite."
            )


@dataclass(frozen=True)
class JointLimit:
    """
    Position limits for one revolute joint.
    """

    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        if not np.isfinite(
            self.minimum
        ):
            raise ValueError(
                "Joint-limit minimum must be finite."
            )

        if not np.isfinite(
            self.maximum
        ):
            raise ValueError(
                "Joint-limit maximum must be finite."
            )

        if self.minimum >= self.maximum:
            raise ValueError(
                "Joint-limit minimum must be smaller than maximum."
            )

    @property
    def centre(self) -> float:
        return 0.5 * (
            self.minimum
            + self.maximum
        )

    @property
    def range(self) -> float:
        return (
            self.maximum
            - self.minimum
        )


@dataclass(frozen=True)
class BaxterForwardKinematicsResult:
    """
    Result of one Baxter forward-kinematics evaluation.

    Attributes:
        joint_values:
            Input physical joint vector in Baxter order:

                s0, s1, e0, e1, w0, w1, w2

        transforms:
            Raw model-frame transforms after every joint.

            Shape:

                (7, 4, 4)

        joint_origins:
            Raw model-frame origins of the base and seven successive
            joint frames.

            Shape:

                (8, 3)

        full_skeleton:
            Calibrated full joint-origin chain.

        raw_full_skeleton:
            Uncalibrated full joint-origin chain.

        reduced_skeleton:
            Calibrated semantic comparison chain:

                shoulder
                elbow
                wrist
                hand

        raw_reduced_skeleton:
            The same chain in the custom DH model frame before
            model-to-measured calibration.

        shoulder_position:
            Calibrated shoulder position.

        elbow_position:
            Calibrated elbow position.

        wrist_position:
            Calibrated wrist position.

        hand_position:
            Calibrated hand point.

        raw_shoulder_position:
            Raw model-frame shoulder position.

        raw_elbow_position:
            Raw model-frame elbow position.

        raw_wrist_position:
            Raw model-frame wrist position.

        raw_hand_position:
            Raw model-frame hand position.

        shoulder_rotation:
            Calibrated combined shoulder rotation after s0 and s1.

        raw_shoulder_rotation:
            Combined shoulder rotation in the custom model frame.

        end_effector_transform:
            Calibrated end-effector transform.

        raw_end_effector_transform:
            Uncalibrated custom-model end-effector transform.

        end_effector_position:
            Calibrated end-effector position.

        end_effector_rotation:
            Calibrated end-effector orientation.

        calibration_rotation:
            Rotation used to transform the custom model into the
            measured frame.

        calibration_translation:
            Translation used to transform the custom model into the
            measured frame.

        calibration_enabled:
            Whether a non-identity calibration is currently installed.
    """

    joint_values: FloatArray

    transforms: FloatArray
    joint_origins: FloatArray

    full_skeleton: FloatArray
    raw_full_skeleton: FloatArray

    reduced_skeleton: FloatArray
    raw_reduced_skeleton: FloatArray

    shoulder_position: FloatArray
    elbow_position: FloatArray
    wrist_position: FloatArray
    hand_position: FloatArray

    raw_shoulder_position: FloatArray
    raw_elbow_position: FloatArray
    raw_wrist_position: FloatArray
    raw_hand_position: FloatArray

    shoulder_rotation: FloatArray
    raw_shoulder_rotation: FloatArray

    end_effector_transform: FloatArray
    raw_end_effector_transform: FloatArray

    end_effector_position: FloatArray
    end_effector_rotation: FloatArray

    calibration_rotation: FloatArray
    calibration_translation: FloatArray
    calibration_enabled: bool


def standard_dh_transform(
    a: float,
    alpha: float,
    d: float,
    theta: float,
) -> FloatArray:
    """
    Construct one standard Denavit-Hartenberg transformation.

    The transformation is:

        RotZ(theta)
        TransZ(d)
        TransX(a)
        RotX(alpha)
    """

    values = np.asarray(
        [
            a,
            alpha,
            d,
            theta,
        ],
        dtype=np.float64,
    )

    if not np.all(
        np.isfinite(values)
    ):
        raise ValueError(
            "DH parameters must contain finite values."
        )

    cosine_theta = float(
        np.cos(theta)
    )

    sine_theta = float(
        np.sin(theta)
    )

    cosine_alpha = float(
        np.cos(alpha)
    )

    sine_alpha = float(
        np.sin(alpha)
    )

    return np.asarray(
        [
            [
                cosine_theta,
                -sine_theta
                * cosine_alpha,
                sine_theta
                * sine_alpha,
                a
                * cosine_theta,
            ],
            [
                sine_theta,
                cosine_theta
                * cosine_alpha,
                -cosine_theta
                * sine_alpha,
                a
                * sine_theta,
            ],
            [
                0.0,
                sine_alpha,
                cosine_alpha,
                d,
            ],
            [
                0.0,
                0.0,
                0.0,
                1.0,
            ],
        ],
        dtype=np.float64,
    )


class BaxterArmModel:
    """
    NumPy forward-kinematics model of one Baxter arm.

    Args:
        limb:
            Either "left" or "right".

        base_transform:
            Optional initial transform for the custom DH model.

        dh_parameters:
            Optional custom seven-row DH parameter model.

        joint_limits:
            Optional custom limits indexed by full Baxter joint name.

        reduced_skeleton_indices:
            Four indices into joint_origins used as:

                shoulder
                elbow
                wrist
                hand

            joint_origins contains:

                0: arm base
                1: after s0
                2: after s1
                3: after e0
                4: after e1
                5: after w0
                6: after w1
                7: after w2

            The indices must be validated against the robot-state
            publisher so both sides use the same semantic points.

        calibration_rotation:
            Optional 3 x 3 model-to-measured rotation.

        calibration_translation:
            Optional three-value model-to-measured translation.
    """
    

    def __init__(
        self,
        limb: str,
        base_transform: Optional[
            ArrayLike
        ] = None,
        dh_parameters: Optional[
            Sequence[DHParameter]
        ] = None,
        joint_limits: Optional[
            Mapping[str, JointLimit]
        ] = None,
        reduced_skeleton_indices: Sequence[
            int
        ] = (
            2,
            3,
            5,
            7,
        ),
        calibration_rotation: Optional[
            ArrayLike
        ] = None,
        calibration_translation: Optional[
            ArrayLike
        ] = None,
    ) -> None:
        self.limb = self._validate_limb(
            limb
        )

        self.joint_names = tuple(
            "{}_{}".format(
                self.limb,
                suffix,
            )
            for suffix in (
                "s0",
                "s1",
                "e0",
                "e1",
                "w0",
                "w1",
                "w2",
            )
        )

        self.base_transform = (
            self._prepare_base_transform(
                base_transform
            )
        )

        if dh_parameters is None:
            self.dh_parameters = (
                self.default_dh_parameters()
            )
        else:
            self.dh_parameters = (
                self._validate_dh_parameters(
                    dh_parameters
                )
            )

        if joint_limits is None:
            self.joint_limits = (
                self.default_joint_limits(
                    self.limb
                )
            )
        else:
            self.joint_limits = (
                self._validate_joint_limits(
                    joint_limits
                )
            )

        self.reduced_skeleton_indices = (
            self._validate_reduced_skeleton_indices(
                reduced_skeleton_indices
            )
        )

        if (
            len(
                self.reduced_skeleton_indices
            )
            != 4
        ):
            raise ValueError(
                "The reduced Baxter skeleton must contain exactly "
                "four points: shoulder, elbow, wrist and hand."
            )

        self._calibration_rotation = (
            self._prepare_rotation_matrix(
                calibration_rotation,
                name="calibration_rotation",
            )
        )

        self._calibration_translation = (
            self._prepare_translation(
                calibration_translation,
                name="calibration_translation",
            )
        )

    @property
    def number_of_joints(self) -> int:
        """
        Number of controllable joints in this Baxter arm.
        """

        return len(self.joint_names)

    @staticmethod
    def default_dh_parameters() -> Tuple[
        DHParameter,
        ...,
    ]:
        """
        Return the default seven-row Baxter arm DH model.
        """

        return (
            DHParameter(
                a=0.06900,
                alpha=-np.pi / 2.0,
                d=0.27035,
                theta_offset=0.0,
            ),
            DHParameter(
                a=0.00000,
                alpha=np.pi / 2.0,
                d=0.00000,
                theta_offset=np.pi / 2.0,
            ),
            DHParameter(
                a=0.06900,
                alpha=-np.pi / 2.0,
                d=0.36435,
                theta_offset=0.0,
            ),
            DHParameter(
                a=0.00000,
                alpha=np.pi / 2.0,
                d=0.00000,
                theta_offset=0.0,
            ),
            DHParameter(
                a=0.01000,
                alpha=-np.pi / 2.0,
                d=0.37429,
                theta_offset=0.0,
            ),
            DHParameter(
                a=0.00000,
                alpha=np.pi / 2.0,
                d=0.00000,
                theta_offset=0.0,
            ),
            DHParameter(
                a=0.00000,
                alpha=0.0,
                d=0.229525,
                theta_offset=0.0,
            ),
        )

    @staticmethod
    def default_joint_limits(
        limb: str,
    ) -> Dict[str, JointLimit]:
        """
        Return default Baxter arm position limits.
        """

        limb_name = (
            BaxterArmModel._validate_limb(
                limb
            )
        )

        suffix_limits = {
            "s0": JointLimit(
                minimum=-1.70167993878,
                maximum=1.70167993878,
            ),
            "s1": JointLimit(
                minimum=-2.147,
                maximum=1.047,
            ),
            "e0": JointLimit(
                minimum=-3.05417993878,
                maximum=3.05417993878,
            ),
            "e1": JointLimit(
                minimum=-0.05,
                maximum=2.618,
            ),
            "w0": JointLimit(
                minimum=-3.059,
                maximum=3.059,
            ),
            "w1": JointLimit(
                minimum=-1.5707,
                maximum=2.094,
            ),
            "w2": JointLimit(
                minimum=-3.059,
                maximum=3.059,
            ),
        }

        return {
            "{}_{}".format(
                limb_name,
                suffix,
            ): limit
            for suffix, limit
            in suffix_limits.items()
        }

    @property
    def lower_bounds(self) -> FloatArray:
        return np.asarray(
            [
                self.joint_limits[
                    name
                ].minimum
                for name in self.joint_names
            ],
            dtype=np.float64,
        )

    @property
    def upper_bounds(self) -> FloatArray:
        return np.asarray(
            [
                self.joint_limits[
                    name
                ].maximum
                for name in self.joint_names
            ],
            dtype=np.float64,
        )

    @property
    def joint_centres(self) -> FloatArray:
        return np.asarray(
            [
                self.joint_limits[
                    name
                ].centre
                for name in self.joint_names
            ],
            dtype=np.float64,
        )

    @property
    def joint_ranges(self) -> FloatArray:
        return np.asarray(
            [
                self.joint_limits[
                    name
                ].range
                for name in self.joint_names
            ],
            dtype=np.float64,
        )

    @property
    def calibration_rotation(
        self,
    ) -> FloatArray:
        return (
            self._calibration_rotation
            .copy()
        )

    @property
    def calibration_translation(
        self,
    ) -> FloatArray:
        return (
            self._calibration_translation
            .copy()
        )

    @property
    def calibration_enabled(
        self,
    ) -> bool:
        """
        Return whether the installed transform differs from identity.
        """

        return not (
            np.allclose(
                self._calibration_rotation,
                np.eye(
                    3,
                    dtype=np.float64,
                ),
                atol=1.0e-10,
            )
            and np.allclose(
                self._calibration_translation,
                np.zeros(
                    3,
                    dtype=np.float64,
                ),
                atol=1.0e-10,
            )
        )

    def set_calibration_transform(
        self,
        rotation_matrix: ArrayLike,
        translation: Optional[
            ArrayLike
        ] = None,
    ) -> None:
        """
        Install a model-to-measured calibration transform.

        The transform is:

            p_measured =
                rotation_matrix @ p_model
                + translation

        Args:
            rotation_matrix:
                Proper 3 x 3 rotation matrix.

            translation:
                Optional three-value translation. The default is zero.
        """

        rotation = (
            self._prepare_rotation_matrix(
                rotation_matrix,
                name="rotation_matrix",
            )
        )

        converted_translation = (
            self._prepare_translation(
                translation,
                name="translation",
            )
        )

        self._calibration_rotation = (
            rotation
        )

        self._calibration_translation = (
            converted_translation
        )

    def set_calibration_from_result(
        self,
        result: object,
    ) -> None:
        """
        Install a ModelCalibrationResult-like object.

        The object must provide:

            rotation_matrix
            translation
            accepted

        This method avoids importing model_calibration.py here and
        therefore prevents a circular dependency.
        """

        accepted = getattr(
            result,
            "accepted",
            None,
        )

        if accepted is not True:
            raise ValueError(
                "Calibration result must be accepted before it is "
                "installed in BaxterArmModel."
            )

        rotation = getattr(
            result,
            "rotation_matrix",
            None,
        )

        translation = getattr(
            result,
            "translation",
            None,
        )

        if rotation is None:
            raise ValueError(
                "Calibration result does not contain rotation_matrix."
            )

        if translation is None:
            raise ValueError(
                "Calibration result does not contain translation."
            )

        self.set_calibration_transform(
            rotation_matrix=rotation,
            translation=translation,
        )

    def clear_calibration(
        self,
    ) -> None:
        """
        Restore the identity model-to-measured transform.
        """

        self._calibration_rotation = np.eye(
            3,
            dtype=np.float64,
        )

        self._calibration_translation = np.zeros(
            3,
            dtype=np.float64,
        )

    def calibration_as_dict(
        self,
    ) -> Dict[str, object]:
        """
        Return the active calibration as JSON-compatible values.
        """

        yaw_radians = float(
            np.arctan2(
                self._calibration_rotation[
                    1,
                    0,
                ],
                self._calibration_rotation[
                    0,
                    0,
                ],
            )
        )

        return {
            "enabled": (
                self.calibration_enabled
            ),
            "rotation_matrix": (
                self._calibration_rotation
                .tolist()
            ),
            "translation": (
                self._calibration_translation
                .tolist()
            ),
            "yaw_radians": yaw_radians,
            "yaw_degrees": float(
                np.degrees(
                    yaw_radians
                )
            ),
        }

    def forward_kinematics(
        self,
        joint_values: ArrayLike,
        clamp_to_limits: bool = False,
    ) -> BaxterForwardKinematicsResult:
        """
        Calculate forward kinematics for one seven-joint configuration.

        The raw custom-model geometry is calculated first. The installed
        model-to-measured transform is then applied to produce the
        calibrated skeleton used by the retargeting cost.
        """

        q = self.as_joint_vector(
            joint_values
        )

        if clamp_to_limits:
            q = self.clamp_joint_values(
                q
            )
        else:
            self.validate_joint_values(
                q
            )

        current_transform = (
            self.base_transform.copy()
        )

        transforms = np.empty(
            (
                _NUMBER_OF_JOINTS,
                4,
                4,
            ),
            dtype=np.float64,
        )

        joint_origins = np.empty(
            (
                _NUMBER_OF_JOINT_ORIGINS,
                3,
            ),
            dtype=np.float64,
        )

        joint_origins[0] = (
            current_transform[
                :3,
                3,
            ]
        )

        for index, parameter in enumerate(
            self.dh_parameters
        ):
            theta = (
                float(
                    q[index]
                )
                + parameter.theta_offset
            )

            local_transform = (
                standard_dh_transform(
                    a=parameter.a,
                    alpha=parameter.alpha,
                    d=parameter.d,
                    theta=theta,
                )
            )

            current_transform = (
                current_transform
                @ local_transform
            )

            transforms[index] = (
                current_transform
            )

            joint_origins[
                index + 1
            ] = (
                current_transform[
                    :3,
                    3,
                ]
            )

        raw_end_effector_transform = (
            transforms[-1].copy()
        )

        raw_full_skeleton = (
            joint_origins.copy()
        )

        selected_indices = list(
            self.reduced_skeleton_indices
        )

        raw_reduced_absolute = (
            joint_origins[
                selected_indices
            ].copy()
        )

        # The human target is shoulder-relative, so the robot comparison
        # skeleton must use the selected robot shoulder as its origin.
        raw_reduced_skeleton = (
            raw_reduced_absolute
            - raw_reduced_absolute[0]
        )

        raw_shoulder_position = (
            raw_reduced_skeleton[
                0
            ].copy()
        )

        raw_elbow_position = (
            raw_reduced_skeleton[
                1
            ].copy()
        )

        raw_wrist_position = (
            raw_reduced_skeleton[
                2
            ].copy()
        )

        raw_hand_position = (
            raw_reduced_skeleton[
                3
            ].copy()
        )

        # transforms[1] is the cumulative transform after s0 and s1.
        # It therefore represents the combined two-DoF shoulder frame.
        raw_shoulder_rotation = (
            transforms[
                1
            ][
                :3,
                :3,
            ].copy()
        )

        reduced_skeleton = (
            self.transform_model_points(
                raw_reduced_skeleton
            )
        )

        # Preserve shoulder-relative semantics after calibration. This
        # also removes any calibration translation from the comparison
        # chain.
        reduced_skeleton = (
            reduced_skeleton
            - reduced_skeleton[0]
        )

        shoulder_position = (
            reduced_skeleton[
                0
            ].copy()
        )

        elbow_position = (
            reduced_skeleton[
                1
            ].copy()
        )

        wrist_position = (
            reduced_skeleton[
                2
            ].copy()
        )

        hand_position = (
            reduced_skeleton[
                3
            ].copy()
        )

        shoulder_rotation = (
            self._calibration_rotation
            @ raw_shoulder_rotation
        )

        full_skeleton = (
            self.transform_model_points(
                raw_full_skeleton
            )
        )

        raw_end_effector_position = (
            raw_end_effector_transform[
                :3,
                3,
            ].copy()
        )

        raw_end_effector_rotation = (
            raw_end_effector_transform[
                :3,
                :3,
            ].copy()
        )

        end_effector_position = (
            self.transform_model_point(
                raw_end_effector_position
            )
        )

        end_effector_rotation = (
            self._calibration_rotation
            @ raw_end_effector_rotation
        )

        end_effector_transform = np.eye(
            4,
            dtype=np.float64,
        )

        end_effector_transform[
            :3,
            :3,
        ] = (
            end_effector_rotation
        )

        end_effector_transform[
            :3,
            3,
        ] = (
            end_effector_position
        )

        return BaxterForwardKinematicsResult(
            joint_values=q.copy(),

            transforms=(
                transforms.copy()
            ),
            joint_origins=(
                joint_origins.copy()
            ),

            full_skeleton=(
                full_skeleton.copy()
            ),
            raw_full_skeleton=(
                raw_full_skeleton.copy()
            ),

            reduced_skeleton=(
                reduced_skeleton.copy()
            ),
            raw_reduced_skeleton=(
                raw_reduced_skeleton.copy()
            ),

            shoulder_position=(
                shoulder_position
            ),
            elbow_position=(
                elbow_position
            ),
            wrist_position=(
                wrist_position
            ),
            hand_position=(
                hand_position
            ),

            raw_shoulder_position=(
                raw_shoulder_position
            ),
            raw_elbow_position=(
                raw_elbow_position
            ),
            raw_wrist_position=(
                raw_wrist_position
            ),
            raw_hand_position=(
                raw_hand_position
            ),

            shoulder_rotation=(
                shoulder_rotation.copy()
            ),
            raw_shoulder_rotation=(
                raw_shoulder_rotation.copy()
            ),

            end_effector_transform=(
                end_effector_transform
            ),
            raw_end_effector_transform=(
                raw_end_effector_transform
            ),

            end_effector_position=(
                end_effector_position
            ),
            end_effector_rotation=(
                end_effector_rotation
            ),

            calibration_rotation=(
                self._calibration_rotation
                .copy()
            ),
            calibration_translation=(
                self._calibration_translation
                .copy()
            ),
            calibration_enabled=(
                self.calibration_enabled
            ),
        )

    def transform_model_point(
        self,
        point: ArrayLike,
    ) -> FloatArray:
        """
        Transform one custom-model point into the measured frame.
        """

        converted = self._as_point(
            point,
            "point",
        )

        return (
            self._calibration_rotation
            @ converted
            + self._calibration_translation
        )

    def transform_model_points(
        self,
        points: ArrayLike,
    ) -> FloatArray:
        """
        Transform model-frame points into the measured robot frame.

        Points are stored as rows, therefore:

            points_measured =
                points_model @ R.T
                + translation
        """

        converted = self._as_points(
            points,
            "points",
        )

        return (
            converted
            @ self._calibration_rotation.T
            + self._calibration_translation
        )

    def transform_model_vector(
        self,
        vector: ArrayLike,
    ) -> FloatArray:
        """
        Rotate one model-frame vector without translation.
        """

        converted = self._as_point(
            vector,
            "vector",
        )

        return (
            self._calibration_rotation
            @ converted
        )

    def inverse_transform_point(
        self,
        point: ArrayLike,
    ) -> FloatArray:
        """
        Transform one measured-frame point into the custom model frame.
        """

        converted = self._as_point(
            point,
            "point",
        )

        return (
            self._calibration_rotation.T
            @ (
                converted
                - self._calibration_translation
            )
        )

    def inverse_transform_points(
        self,
        points: ArrayLike,
    ) -> FloatArray:
        """
        Transform measured-frame row points into the model frame.
        """

        converted = self._as_points(
            points,
            "points",
        )

        return (
            converted
            - self._calibration_translation
        ) @ self._calibration_rotation

    def joint_dict_to_vector(
        self,
        joint_positions: Mapping[
            str,
            float,
        ],
    ) -> FloatArray:
        """
        Convert named Baxter joints into fixed vector order.
        """

        missing = [
            name
            for name in self.joint_names
            if name not in joint_positions
        ]

        if missing:
            raise ValueError(
                "Missing Baxter joints: {}.".format(
                    ", ".join(
                        missing
                    )
                )
            )

        return self.as_joint_vector(
            [
                joint_positions[
                    name
                ]
                for name in self.joint_names
            ]
        )

    def joint_vector_to_dict(
        self,
        joint_values: ArrayLike,
    ) -> Dict[str, float]:
        """
        Convert a seven-value vector into a joint dictionary.
        """

        q = self.as_joint_vector(
            joint_values
        )

        return {
            name: float(value)
            for name, value in zip(
                self.joint_names,
                q,
            )
        }

    def clamp_joint_values(
        self,
        joint_values: ArrayLike,
    ) -> FloatArray:
        """
        Clip every joint to its configured position limits.
        """

        q = self.as_joint_vector(
            joint_values
        )

        return np.clip(
            q,
            self.lower_bounds,
            self.upper_bounds,
        )

    def validate_joint_values(
        self,
        joint_values: ArrayLike,
        tolerance: float = 1.0e-9,
    ) -> None:
        """
        Verify that all joints lie inside configured bounds.
        """

        if tolerance < 0.0:
            raise ValueError(
                "tolerance must be non-negative."
            )

        q = self.as_joint_vector(
            joint_values
        )

        below = (
            q
            < (
                self.lower_bounds
                - tolerance
            )
        )

        above = (
            q
            > (
                self.upper_bounds
                + tolerance
            )
        )

        if np.any(
            below
        ) or np.any(
            above
        ):
            invalid_entries = []

            for index, name in enumerate(
                self.joint_names
            ):
                if (
                    below[index]
                    or above[index]
                ):
                    invalid_entries.append(
                        "{}={:.6f}, expected "
                        "[{:.6f}, {:.6f}]".format(
                            name,
                            q[index],
                            self.lower_bounds[
                                index
                            ],
                            self.upper_bounds[
                                index
                            ],
                        )
                    )

            raise ValueError(
                "Joint values outside limits: {}.".format(
                    "; ".join(
                        invalid_entries
                    )
                )
            )

    @staticmethod
    def as_joint_vector(
        joint_values: ArrayLike,
    ) -> FloatArray:
        """
        Convert input into a finite seven-value vector.
        """

        vector = np.asarray(
            joint_values,
            dtype=np.float64,
        )

        if vector.shape != (
            _NUMBER_OF_JOINTS,
        ):
            raise ValueError(
                "joint_values must have shape (7,), "
                "received {}.".format(
                    vector.shape
                )
            )

        if not np.all(
            np.isfinite(
                vector
            )
        ):
            raise ValueError(
                "joint_values contains NaN or infinite values."
            )

        return vector.copy()

    @staticmethod
    def _validate_limb(
        limb: str,
    ) -> str:
        normalized = str(
            limb
        ).strip().lower()

        if normalized not in {
            "left",
            "right",
        }:
            raise ValueError(
                "limb must be 'left' or 'right', "
                "received {!r}.".format(
                    limb
                )
            )

        return normalized

    @staticmethod
    def _prepare_base_transform(
        base_transform: Optional[
            ArrayLike
        ],
    ) -> FloatArray:
        if base_transform is None:
            return np.eye(
                4,
                dtype=np.float64,
            )

        transform = np.asarray(
            base_transform,
            dtype=np.float64,
        )

        if transform.shape != (
            4,
            4,
        ):
            raise ValueError(
                "base_transform must have shape (4, 4), "
                "received {}.".format(
                    transform.shape
                )
            )

        if not np.all(
            np.isfinite(
                transform
            )
        ):
            raise ValueError(
                "base_transform contains non-finite values."
            )

        expected_last_row = np.asarray(
            [
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            dtype=np.float64,
        )

        if not np.allclose(
            transform[3],
            expected_last_row,
            atol=1.0e-8,
        ):
            raise ValueError(
                "base_transform must be homogeneous."
            )

        rotation = transform[
            :3,
            :3,
        ]

        BaxterArmModel._validate_rotation_matrix(
            rotation,
            "base_transform rotation",
        )

        return transform.copy()

    @staticmethod
    def _prepare_rotation_matrix(
        value: Optional[
            ArrayLike
        ],
        name: str,
    ) -> FloatArray:
        if value is None:
            return np.eye(
                3,
                dtype=np.float64,
            )

        matrix = np.asarray(
            value,
            dtype=np.float64,
        )

        BaxterArmModel._validate_rotation_matrix(
            matrix,
            name,
        )

        return matrix.copy()

    @staticmethod
    def _prepare_translation(
        value: Optional[
            ArrayLike
        ],
        name: str,
    ) -> FloatArray:
        if value is None:
            return np.zeros(
                3,
                dtype=np.float64,
            )

        translation = np.asarray(
            value,
            dtype=np.float64,
        )

        if translation.shape != (
            3,
        ):
            raise ValueError(
                "{} must have shape (3,), "
                "received {}.".format(
                    name,
                    translation.shape,
                )
            )

        if not np.all(
            np.isfinite(
                translation
            )
        ):
            raise ValueError(
                "{} contains non-finite values.".format(
                    name
                )
            )

        return translation.copy()

    @staticmethod
    def _validate_rotation_matrix(
        matrix: ArrayLike,
        name: str,
    ) -> None:
        converted = np.asarray(
            matrix,
            dtype=np.float64,
        )

        if converted.shape != (
            3,
            3,
        ):
            raise ValueError(
                "{} must have shape (3, 3), "
                "received {}.".format(
                    name,
                    converted.shape,
                )
            )

        if not np.all(
            np.isfinite(
                converted
            )
        ):
            raise ValueError(
                "{} contains non-finite values.".format(
                    name
                )
            )

        identity = np.eye(
            3,
            dtype=np.float64,
        )

        if not np.allclose(
            converted.T
            @ converted,
            identity,
            atol=1.0e-5,
        ):
            raise ValueError(
                "{} must be orthonormal.".format(
                    name
                )
            )

        determinant = float(
            np.linalg.det(
                converted
            )
        )

        if not np.isclose(
            determinant,
            1.0,
            atol=1.0e-5,
        ):
            raise ValueError(
                "{} must have determinant +1, "
                "received {}.".format(
                    name,
                    determinant,
                )
            )

    @staticmethod
    def _validate_dh_parameters(
        parameters: Sequence[
            DHParameter
        ],
    ) -> Tuple[
        DHParameter,
        ...,
    ]:
        rows = tuple(
            parameters
        )

        if len(
            rows
        ) != _NUMBER_OF_JOINTS:
            raise ValueError(
                "Exactly seven DH rows are required, "
                "received {}.".format(
                    len(
                        rows
                    )
                )
            )

        for index, row in enumerate(
            rows
        ):
            if not isinstance(
                row,
                DHParameter,
            ):
                raise ValueError(
                    "DH row {} must be a DHParameter.".format(
                        index
                    )
                )

        return rows

    def _validate_joint_limits(
        self,
        limits: Mapping[
            str,
            JointLimit,
        ],
    ) -> Dict[
        str,
        JointLimit,
    ]:
        missing = [
            name
            for name in self.joint_names
            if name not in limits
        ]

        if missing:
            raise ValueError(
                "Missing joint limits: {}.".format(
                    ", ".join(
                        missing
                    )
                )
            )

        validated: Dict[
            str,
            JointLimit,
        ] = {}

        for name in self.joint_names:
            limit = limits[
                name
            ]

            if not isinstance(
                limit,
                JointLimit,
            ):
                raise ValueError(
                    "Limit for {} must be a "
                    "JointLimit.".format(
                        name
                    )
                )

            validated[
                name
            ] = limit

        return validated

    @staticmethod
    def _validate_reduced_skeleton_indices(
        indices: Sequence[int],
    ) -> Tuple[int, ...]:
        converted = tuple(
            int(value)
            for value in indices
        )

        if len(
            converted
        ) < 2:
            raise ValueError(
                "The reduced skeleton must contain at least two points."
            )

        if len(
            set(
                converted
            )
        ) != len(
            converted
        ):
            raise ValueError(
                "Reduced-skeleton indices must be unique."
            )

        if any(
            value < 0
            or value
            > _NUMBER_OF_JOINTS
            for value in converted
        ):
            raise ValueError(
                "Reduced-skeleton indices must be between 0 and 7."
            )

        if tuple(
            sorted(
                converted
            )
        ) != converted:
            raise ValueError(
                "Reduced-skeleton indices must be increasing."
            )

        return converted

    @staticmethod
    def _as_point(
        value: ArrayLike,
        name: str,
    ) -> FloatArray:
        point = np.asarray(
            value,
            dtype=np.float64,
        )

        if point.shape != (
            3,
        ):
            raise ValueError(
                "{} must have shape (3,), "
                "received {}.".format(
                    name,
                    point.shape,
                )
            )

        if not np.all(
            np.isfinite(
                point
            )
        ):
            raise ValueError(
                "{} contains non-finite values.".format(
                    name
                )
            )

        return point.copy()

    @staticmethod
    def _as_points(
        value: ArrayLike,
        name: str,
    ) -> FloatArray:
        points = np.asarray(
            value,
            dtype=np.float64,
        )

        if (
            points.ndim != 2
            or points.shape[1]
            != 3
        ):
            raise ValueError(
                "{} must have shape (N, 3), "
                "received {}.".format(
                    name,
                    points.shape,
                )
            )

        if points.shape[0] < 1:
            raise ValueError(
                "{} must contain at least one point.".format(
                    name
                )
            )

        if not np.all(
            np.isfinite(
                points
            )
        ):
            raise ValueError(
                "{} contains non-finite values.".format(
                    name
                )
            )

        return points.copy()