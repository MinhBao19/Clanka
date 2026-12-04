import numpy as np

from scipy.spatial.transform import Rotation

from robotsim.kinematics.types import Pose

from robotsim.kinematics.exceptions import (
    KinematicsValidationError,
)


def pose_to_matrix(
    pose: Pose,
) -> np.ndarray:

    matrix = np.eye(
        4,
        dtype=np.float64,
    )

    matrix[:3, :3] = Rotation.from_quat(
        pose.orientation
    ).as_matrix()

    matrix[:3, 3] = pose.position

    return matrix


def matrix_to_pose(
    matrix: np.ndarray,
) -> Pose:

    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    if matrix.shape != (4, 4):
        raise KinematicsValidationError(
            "Transformation matrix must have shape (4, 4)"
        )

    if not np.all(np.isfinite(matrix)):
        raise KinematicsValidationError(
            "Transformation contains non-finite values"
        )

    if not np.allclose(
        matrix[3],
        [0.0, 0.0, 0.0, 1.0],
        atol=1e-9,
        rtol=0.0,
    ):
        raise KinematicsValidationError(
            "Invalid homogeneous transformation"
        )

    rotation = matrix[:3, :3]

    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1e-7,
        rtol=0.0,
    ):
        raise KinematicsValidationError(
            "Rotation matrix is not orthonormal"
        )

    if not np.isclose(
        np.linalg.det(rotation),
        1.0,
        atol=1e-7,
        rtol=0.0,
    ):
        raise KinematicsValidationError(
            "Rotation matrix must have determinant +1"
        )

    quaternion = Rotation.from_matrix(
        rotation
    ).as_quat()

    return Pose(
        position=tuple(matrix[:3, 3]),
        orientation=tuple(quaternion),
    )


def compose_poses(
    first: Pose,
    second: Pose,
) -> Pose:
    """
    Compose T_AB and T_BC to obtain T_AC.
    """

    first_rotation = Rotation.from_quat(
        first.orientation
    )

    second_rotation = Rotation.from_quat(
        second.orientation
    )

    position = (
        np.asarray(first.position)
        + first_rotation.apply(second.position)
    )

    orientation = (
        first_rotation * second_rotation
    ).as_quat()

    return Pose(
        position=tuple(position),
        orientation=tuple(orientation),
    )


def inverse_pose(
    pose: Pose,
) -> Pose:

    rotation = Rotation.from_quat(
        pose.orientation
    ).inv()

    position = rotation.apply(
        -np.asarray(pose.position)
    )

    return Pose(
        position=tuple(position),
        orientation=tuple(rotation.as_quat()),
    )


def relative_pose(
    reference: Pose,
    target: Pose,
) -> Pose:
    """
    Express a target pose in the reference frame.

    Both input poses must initially be expressed
    in the same coordinate frame.
    """

    return compose_poses(
        inverse_pose(reference),
        target,
    )


def transform_point(
    pose: Pose,
    point,
) -> np.ndarray:

    from robotsim.kinematics.types import (
        validate_vector,
    )

    point = validate_vector(
        point,
        3,
        "Point",
    )

    rotation = Rotation.from_quat(
        pose.orientation
    )

    return (
        rotation.apply(point)
        + np.asarray(pose.position)
    )


def orientation_error(
    current: Pose,
    target: Pose,
) -> np.ndarray:
    """
    Rotation vector taking the current orientation
    to the target orientation.

    The rotation vector is expressed in the
    common parent coordinate frame.
    """

    current_rotation = Rotation.from_quat(
        current.orientation
    )

    target_rotation = Rotation.from_quat(
        target.orientation
    )

    return (
        target_rotation
        * current_rotation.inv()
    ).as_rotvec()
