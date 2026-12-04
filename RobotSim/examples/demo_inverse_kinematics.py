from pathlib import Path

import numpy as np

from robotsim.configuration.loader import (
    ConfigLoader,
)

from robotsim.core.engine import (
    SimulationEngine,
)

from robotsim.kinematics import (
    Pose,
    IKMode,
    IKOptions,
    DampedLeastSquaresSolver,
)


def evaluate_robot(robot):

    print("\n" + "=" * 70)

    print("ROBOT:", robot.name)

    print("=" * 70)

    context = robot.create_kinematics_context()

    solver = DampedLeastSquaresSolver()

    names = tuple(
        name
        for name in robot.controllable_joint_names
        if robot.metadata.get_joint(name).is_scalar
    )

    body = (
        "hand"
        if "hand" in robot.body_names
        else robot.metadata.get_joint(
            names[-1]
        ).body_name
    )

    reference = next(
        (
            item.name
            for item in robot.metadata.bodies
            if item.parent_name is None
        ),
        None,
    )

    tool = Pose(
        position=(0.0, 0.0, 0.1),
    )

    captured = context.get_joint_positions()

    seed = {
        name: float(captured[name])
        for name in names
    }

    rng = np.random.default_rng(42)

    print("Target body:", body)

    print("Reference body:", reference)

    print("Selected joints:", names)

    print("Initial configuration:", seed)

    count = 30

    # Generate nearby reachable targets.
    targets = []

    for _ in range(count):

        candidate = {}

        for name in names:

            joint = robot.metadata.get_joint(
                name
            )

            value = (
                seed[name]
                + rng.uniform(-0.25, 0.25)
            )

            if (
                joint.limited
                and joint.position_range is not None
            ):

                lower, upper = (
                    joint.position_range
                )

                value = np.clip(
                    value,
                    lower,
                    upper,
                )

            candidate[name] = float(value)

        target = context.forward(
            body,
            candidate,
            reference_body=reference,
            tool=tool,
        ).pose

        targets.append(target)

    for mode in (
        IKMode.POSITION,
        IKMode.POSE,
    ):

        print("\n" + "-" * 70)

        print("IK MODE:", mode.value)

        print("-" * 70)

        results = []

        options = IKOptions(
            mode=mode,
            max_iterations=150,
        )

        for index, target in enumerate(targets):

            result = solver.solve(
                context,
                body,
                target,
                joint_names=names,
                reference_body=reference,
                tool=tool,
                options=options,
            )

            results.append(result)

            print(
                f"Target {index + 1:02d}: "
                f"{result.status.value:15s} "
                f"iter={result.iterations:3d} "
                f"pos={result.position_error * 1000:9.4f} mm "
                f"rot={np.degrees(result.orientation_error):8.4f} deg "
                f"time={result.elapsed_ms:8.3f} ms"
            )

            for name, value in (
                result.joint_positions.items()
            ):

                joint = robot.metadata.get_joint(
                    name
                )

                if (
                    joint.limited
                    and joint.position_range is not None
                ):

                    lower, upper = (
                        joint.position_range
                    )

                    assert lower <= value <= upper

            if result.success:

                assert (
                    result.position_error
                    <= options.position_tolerance
                )

                if mode == IKMode.POSE:

                    assert (
                        result.orientation_error
                        <= options.orientation_tolerance
                    )

        successes = [
            result
            for result in results
            if result.success
        ]

        times = np.asarray([
            result.elapsed_ms
            for result in results
        ])

        print("\nSummary:")

        print(
            f"Success: {len(successes)}/{count}"
        )

        print(
            f"Success rate: "
            f"{100 * len(successes) / count:.2f}%"
        )

        print(
            f"Mean latency: "
            f"{np.mean(times):.3f} ms"
        )

        print(
            f"Median latency: "
            f"{np.median(times):.3f} ms"
        )

        print(
            f"95th percentile: "
            f"{np.percentile(times, 95):.3f} ms"
        )

        print(
            f"Maximum latency: "
            f"{np.max(times):.3f} ms"
        )

        if successes:

            print(
                f"Mean successful iterations: "
                f"{np.mean([r.iterations for r in successes]):.2f}"
            )

            print(
                f"Mean successful position error: "
                f"{np.mean([r.position_error for r in successes]) * 1000:.5f} mm"
            )

            if mode == IKMode.POSE:

                print(
                    f"Mean successful orientation error: "
                    f"{np.degrees(np.mean([r.orientation_error for r in successes])):.5f} deg"
                )

        # Validate the robot convenience interface.
        direct = robot.inverse_kinematics(
            body,
            targets[0],
            joint_names=names,
            reference_body=reference,
            tool=tool,
            options=options,
        )

        print(
            "Robot interface:",
            direct.status.value,
        )

        assert direct.status == results[0].status

        for name in names:

            assert np.isclose(
                direct.joint_positions[name],
                results[0].joint_positions[name],
                atol=1e-9,
            )


def main():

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
            "PASS: Joint bounds and reported "
            "convergence validated"
        )

        print("=" * 70)


if __name__ == "__main__":

    main()
