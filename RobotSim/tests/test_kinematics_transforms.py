import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from robotsim.kinematics import (
    Pose,
    pose_to_matrix,
    matrix_to_pose,
    compose_poses,
    inverse_pose,
    relative_pose,
    transform_point,
    orientation_error,
    KinematicsValidationError,
)


def assert_same_pose(
    first,
    second,
    atol=1e-9,
):

    np.testing.assert_allclose(
        pose_to_matrix(first),
        pose_to_matrix(second),
        atol=atol,
        rtol=0.0,
    )


def test_identity_pose():

    pose = Pose.identity()

    np.testing.assert_allclose(
        pose_to_matrix(pose),
        np.eye(4),
    )


def test_quaternion_normalisation():

    pose = Pose(
        orientation=(0, 0, 0, 2),
    )

    assert pose.orientation == (
        0.0,
        0.0,
        0.0,
        1.0,
    )


@pytest.mark.parametrize(
    "position",
    [
        (1, 2),
        (1, 2, 3, 4),
        (np.nan, 0, 0),
        (np.inf, 0, 0),
        (True, 0, 0),
        ("1", 0, 0),
    ],
)
def test_invalid_position(position):

    with pytest.raises(
        KinematicsValidationError
    ):

        Pose(position=position)


@pytest.mark.parametrize(
    "orientation",
    [
        (0, 0, 0, 0),
        (0, 0, 0),
        (0, 0, 0, np.nan),
        (0, 0, 0, np.inf),
    ],
)
def test_invalid_orientation(orientation):

    with pytest.raises(
        KinematicsValidationError
    ):

        Pose(orientation=orientation)


def test_matrix_roundtrip():

    pose = Pose(
        position=(1, 2, 3),
        orientation=tuple(
            Rotation.from_euler(
                "xyz",
                [0.3, -0.5, 0.8],
            ).as_quat()
        ),
    )

    recovered = matrix_to_pose(
        pose_to_matrix(pose)
    )

    assert_same_pose(
        pose,
        recovered,
    )


def test_pose_composition():

    first = Pose(
        position=(1, 0, 0),
        orientation=tuple(
            Rotation.from_euler(
                "z",
                90,
                degrees=True,
            ).as_quat()
        ),
    )

    second = Pose(
        position=(1, 0, 0),
    )

    result = compose_poses(
        first,
        second,
    )

    np.testing.assert_allclose(
        result.position,
        [1, 1, 0],
        atol=1e-9,
    )


def test_pose_inverse():

    pose = Pose(
        position=(1, -2, 3),
        orientation=tuple(
            Rotation.from_euler(
                "xyz",
                [0.4, 0.5, 0.6],
            ).as_quat()
        ),
    )

    result = compose_poses(
        pose,
        inverse_pose(pose),
    )

    assert_same_pose(
        result,
        Pose.identity(),
    )


def test_relative_pose():

    reference = Pose(
        position=(2, 0, 0),
    )

    target = Pose(
        position=(3, 2, 1),
    )

    result = relative_pose(
        reference,
        target,
    )

    np.testing.assert_allclose(
        result.position,
        [1, 2, 1],
    )


def test_relative_pose_rotated_reference():

    reference = Pose(
        orientation=tuple(
            Rotation.from_euler(
                "z",
                90,
                degrees=True,
            ).as_quat()
        ),
    )

    target = Pose(
        position=(0, 1, 0),
    )

    result = relative_pose(
        reference,
        target,
    )

    np.testing.assert_allclose(
        result.position,
        [1, 0, 0],
        atol=1e-9,
    )


def test_transform_point():

    pose = Pose(
        position=(1, 0, 0),
        orientation=tuple(
            Rotation.from_euler(
                "z",
                90,
                degrees=True,
            ).as_quat()
        ),
    )

    result = transform_point(
        pose,
        (1, 0, 0),
    )

    np.testing.assert_allclose(
        result,
        [1, 1, 0],
        atol=1e-9,
    )


def test_orientation_error():

    current = Pose.identity()

    target = Pose(
        orientation=tuple(
            Rotation.from_euler(
                "z",
                0.5,
            ).as_quat()
        ),
    )

    error = orientation_error(
        current,
        target,
    )

    np.testing.assert_allclose(
        error,
        [0, 0, 0.5],
        atol=1e-9,
    )


def test_quaternion_sign_equivalence():

    first = Pose(
        orientation=(0, 0, 0, 1),
    )

    second = Pose(
        orientation=(0, 0, 0, -1),
    )

    np.testing.assert_allclose(
        orientation_error(first, second),
        np.zeros(3),
        atol=1e-9,
    )


def test_invalid_rotation_matrix():

    matrix = np.eye(4)

    matrix[0, 0] = 2.0

    with pytest.raises(
        KinematicsValidationError
    ):

        matrix_to_pose(matrix)


def test_reflection_is_not_rotation():

    matrix = np.eye(4)

    matrix[0, 0] = -1.0

    with pytest.raises(
        KinematicsValidationError
    ):

        matrix_to_pose(matrix)


def test_random_transform_compositions():

    rng = np.random.default_rng(42)

    for _ in range(100):

        first = Pose(
            position=tuple(
                rng.normal(size=3)
            ),
            orientation=tuple(
                Rotation.random(
                    random_state=rng
                ).as_quat()
            ),
        )

        second = Pose(
            position=tuple(
                rng.normal(size=3)
            ),
            orientation=tuple(
                Rotation.random(
                    random_state=rng
                ).as_quat()
            ),
        )

        result = compose_poses(
            first,
            second,
        )

        expected = (
            pose_to_matrix(first)
            @ pose_to_matrix(second)
        )

        np.testing.assert_allclose(
            pose_to_matrix(result),
            expected,
            atol=1e-9,
        )
