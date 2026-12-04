from pathlib import Path
from time import perf_counter

import numpy as np

from robotsim.configuration.loader import (
    ConfigLoader,
)

from robotsim.core.engine import (
    SimulationEngine,
)

from robotsim.kinematics import (
    Pose,
    pose_to_matrix,
)


def main():

    root = Path.cwd()

    loader = ConfigLoader(root)

    config = loader.load(
        "configs/multi_robot.yaml"
    )

    with SimulationEngine(config) as engine:

        print("=" * 70)
        print("ROBOTSIM FORWARD KINEMATICS")
        print("=" * 70)

        print(
            "Robots:",
            engine.robot_names,
        )

        robot = engine.get_robot(
            "panda_1"
        )

        print(
            "\nRobot:",
            robot.name,
        )

        print(
            "Bodies:",
            robot.body_names,
        )

        print(
            "Joints:",
            robot.joint_names,
        )

        target_body = "hand"

        if target_body not in robot.body_names:

            raise RuntimeError(
                f"Body '{target_body}' not found"
            )

        before = engine.get_state()

        context = (
            robot.create_kinematics_context()
        )

        print(
            "\nCaptured configuration:",
        )

        for name, value in (
            context.get_joint_positions().items()
        ):

            print(
                f"  {name}: {value}"
            )

        current = context.forward(
            target_body
        )

        measured = robot.get_body_pose(
            target_body
        )

        measured_pose = Pose(
            position=measured.position,
            orientation=measured.orientation,
        )

        np.testing.assert_allclose(
            pose_to_matrix(current.pose),
            pose_to_matrix(measured_pose),
            atol=1e-8,
        )

        print(
            "\nCurrent world pose:",
            current.pose,
        )

        hypothetical = context.forward(
            target_body,
            {
                "joint1": 0.5,
                "joint2": -0.3,
            },
        )

        print(
            "\nHypothetical world pose:",
            hypothetical.pose,
        )

        if "link0" in robot.body_names:

            relative = context.forward(
                target_body,
                {
                    "joint1": 0.5,
                    "joint2": -0.3,
                },
                reference_body="link0",
            )

            print(
                "\nRobot-relative pose:",
                relative.pose,
            )

        tcp = context.forward(
            target_body,
            {
                "joint1": 0.5,
                "joint2": -0.3,
            },
            tool=Pose(
                position=(0, 0, 0.1),
            ),
        )

        print(
            "\nTCP world pose:",
            tcp.pose,
        )

        print(
            "\nMulti-robot consistency:"
        )

        panda2 = engine.get_robot(
            "panda_2"
        )

        panda2_context = (
            panda2.create_kinematics_context()
        )

        panda2_pose = (
            panda2_context.forward(
                target_body
            )
        )

        print(
            "Panda 1:",
            current.pose.position,
        )

        print(
            "Panda 2:",
            panda2_pose.pose.position,
        )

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

        print(
            "\nPASS: Live physics state unchanged"
        )

        # Benchmark repeated evaluations using
        # an existing computation context.

        rng = np.random.default_rng(42)

        count = 10000

        candidates = rng.uniform(
            -1.0,
            1.0,
            size=(count, 2),
        )

        for q1, q2 in candidates[:100]:

            context.forward(
                target_body,
                {
                    "joint1": q1,
                    "joint2": q2,
                },
            )

        start = perf_counter()

        for q1, q2 in candidates:

            context.forward(
                target_body,
                {
                    "joint1": q1,
                    "joint2": q2,
                },
            )

        elapsed = (
            perf_counter() - start
        )

        print("\n" + "=" * 70)
        print("FK BENCHMARK")
        print("=" * 70)

        print(
            f"Evaluations: {count:,}"
        )

        print(
            f"Elapsed: {elapsed:.6f} s"
        )

        print(
            f"Throughput: {count / elapsed:,.2f} FK/s"
        )

        print(
            f"Mean evaluation: "
            f"{elapsed / count * 1e6:.2f} us"
        )

        print(
            "\nPASS: Forward kinematics demonstration"
        )


if __name__ == "__main__":

    main()
