from pathlib import Path
from time import perf_counter

import numpy as np

from scipy.spatial.transform import Rotation

from robotsim.configuration.loader import (
    ConfigLoader,
)

from robotsim.core.engine import (
    SimulationEngine,
)

from robotsim.kinematics import Pose


def finite_difference(
    context,
    body,
    configuration,
    joint_names,
    *,
    reference_body=None,
    tool=None,
    epsilon=1e-6,
):

    matrix = np.zeros(
        (6, len(joint_names))
    )

    for index, name in enumerate(
        joint_names
    ):

        positive = dict(configuration)

        negative = dict(configuration)

        positive[name] += epsilon

        negative[name] -= epsilon

        first = context.forward(
            body,
            positive,
            reference_body=reference_body,
            tool=tool,
            enforce_limits=False,
        ).pose

        second = context.forward(
            body,
            negative,
            reference_body=reference_body,
            tool=tool,
            enforce_limits=False,
        ).pose

        matrix[:3, index] = (
            np.asarray(first.position)
            - np.asarray(second.position)
        ) / (2.0 * epsilon)

        first_rotation = (
            Rotation.from_quat(
                first.orientation
            )
        )

        second_rotation = (
            Rotation.from_quat(
                second.orientation
            )
        )

        matrix[3:, index] = (
            first_rotation
            * second_rotation.inv()
        ).as_rotvec() / (2.0 * epsilon)

    return matrix


def evaluate_robot(robot):

    print("\n" + "=" * 70)

    print("ROBOT:", robot.name)

    print("=" * 70)

    context = (
        robot.create_kinematics_context()
    )

    joint_names = tuple(
        name
        for name in robot.controllable_joint_names
        if robot.metadata.get_joint(name).is_scalar
    )

    if not joint_names:

        raise RuntimeError(
            "No scalar controllable joints"
        )

    configuration = {
        name: float(value)
        for name, value in (
            context.get_joint_positions().items()
        )
        if name in joint_names
    }

    # Select the body associated with the
    # final controllable joint.
    #
    # For Panda, use the hand body explicitly
    # when it is available.

    body = (
        "hand"
        if "hand" in robot.body_names
        else robot.metadata.get_joint(
            joint_names[-1]
        ).body_name
    )

    reference = next(
        (
            candidate.name
            for candidate in robot.metadata.bodies
            if candidate.parent_name is None
        ),
        None,
    )

    tool = Pose(
        position=(0.0, 0.0, 0.1),
    )

    result = context.jacobian(
        body,
        configuration,
        joint_names=joint_names,
        reference_body=reference,
        tool=tool,
        enforce_limits=False,
    )

    print("Target body:", body)

    print("Reference body:", reference)

    print("Joints:", joint_names)

    print("Jacobian shape:", result.shape)

    print("\nJacobian:")

    print(result.matrix)

    print("\nTCP pose:", result.pose)

    diagnostics = result.diagnostics()

    print("\nDiagnostics:")

    print("Rank:", diagnostics.rank)

    print(
        "Singular values:",
        diagnostics.singular_values,
    )

    print(
        "Condition number:",
        diagnostics.condition_number,
    )

    print(
        "Full row rank:",
        diagnostics.full_row_rank,
    )

    numerical = finite_difference(
        context,
        body,
        configuration,
        joint_names,
        reference_body=reference,
        tool=tool,
    )

    maximum_error = float(
        np.max(
            np.abs(
                result.matrix - numerical
            )
        )
    )

    print(
        "\nMaximum finite-difference error:",
        f"{maximum_error:.3e}",
    )

    np.testing.assert_allclose(
        result.matrix,
        numerical,
        atol=1e-7,
        rtol=1e-6,
    )

    print(
        "PASS: Numerical Jacobian validation"
    )

    # Compare FK and Jacobian performance
    # using the same captured configuration.

    count = 5000

    for _ in range(100):

        context.jacobian(
            body,
            configuration,
            joint_names=joint_names,
            reference_body=reference,
            tool=tool,
            enforce_limits=False,
        )

    start = perf_counter()

    for _ in range(count):

        context.jacobian(
            body,
            configuration,
            joint_names=joint_names,
            reference_body=reference,
            tool=tool,
            enforce_limits=False,
        )

    elapsed = perf_counter() - start

    print("\nJacobian benchmark:")

    print(f"Evaluations: {count:,}")

    print(f"Elapsed: {elapsed:.6f} s")

    print(
        f"Throughput: "
        f"{count / elapsed:,.2f} evaluations/s"
    )

    print(
        f"Mean latency: "
        f"{elapsed / count * 1e6:.2f} us"
    )


def main():

    np.set_printoptions(
        precision=6,
        suppress=True,
        linewidth=120,
    )

    loader = ConfigLoader(
        Path.cwd()
    )

    config = loader.load(
        "configs/multi_robot.yaml"
    )

    with SimulationEngine(config) as engine:

        before = engine.get_state()

        for robot in engine.robots:

            evaluate_robot(robot)

        after = engine.get_state()

        np.testing.assert_array_equal(
            before.qpos,
            after.qpos,
        )

        np.testing.assert_array_equal(
            before.qvel,
            after.qvel,
        )

        np.testing.assert_array_equal(
            before.ctrl,
            after.ctrl,
        )

        assert before.time == after.time

        print("\n" + "=" * 70)

        print(
            "PASS: Live physics state unchanged"
        )

        print(
            "PASS: All robot Jacobian validations"
        )

        print("=" * 70)


if __name__ == "__main__":

    main()
