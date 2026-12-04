from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from robotsim.configuration import ConfigLoader
from robotsim.core import SimulationEngine
from robotsim.diagnostics import configure_logging


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/multi_robot.yaml",
    )

    args = parser.parse_args()

    config = ConfigLoader(ROOT).load(
        args.config
    )

    config.simulation.mode = "fixed_step"

    configure_logging(config.logging)

    with SimulationEngine(config) as engine:

        print("\n" + "=" * 70)
        print("MULTI-ROBOT SIMULATION DEMONSTRATION")
        print("=" * 70)

        print("\nScene:", engine.scene.name)

        print("\nEntities:")

        for entity in engine.scene.entities:

            print(
                f"{entity.name:20s}"
                f"{entity.type.value:15s}"
                f"{entity.namespace}"
            )

        print("\nModel information:")

        info = engine.get_model_info()

        print("Bodies:", info.body_count)
        print("Joints:", info.joint_count)
        print("Qpos:", info.position_count)
        print("DOF:", info.dof_count)
        print("Actuators:", info.actuator_count)

        print("\nRobot interfaces:")

        for robot in engine.robots:

            print(
                f"{robot.name:20s}"
                f"Joints={len(robot.joint_names):2d} | "
                f"Actuators={len(robot.actuator_names):2d} | "
                f"Controllable="
                f"{len(robot.controllable_joint_names):2d}"
            )

        panda_1 = engine.get_robot("panda_1")

        panda_2 = engine.get_robot("panda_2")

        ur5e = engine.get_robot("ur5e_1")

        initial_state = engine.get_state()

        print("\nInitial robot positions:")

        for robot in engine.robots:

            print(
                robot.name,
                engine.get_entity_pose(robot.name),
            )

        print("\nInitial cube position:")

        print(engine.get_entity_pose("cube_1"))

        print("\nApplying independent commands...")

        panda_1.set_joint_position(
            "joint1",
            0.3,
        )

        panda_2.set_joint_position(
            "joint1",
            -0.2,
        )

        ur5e.set_joint_position(
            "shoulder_pan_joint",
            -1.2,
        )

        engine.step(1000)

        print("\nMeasured joint positions:")

        results = (
            (
                "panda_1",
                panda_1.get_joint_position("joint1"),
                0.3,
            ),
            (
                "panda_2",
                panda_2.get_joint_position("joint1"),
                -0.2,
            ),
            (
                "ur5e_1",
                ur5e.get_joint_position(
                    "shoulder_pan_joint"
                ),
                -1.2,
            ),
        )

        for name, actual, target in results:

            print(
                f"{name:20s}"
                f"Target={target:9.5f} | "
                f"Actual={actual:9.5f} | "
                f"Error={actual-target:9.5f}"
            )

            assert abs(actual - target) < 0.03

        print("\nIndependent robot control: PASS")

        cube_pose = engine.get_entity_pose(
            "cube_1"
        )

        print("\nFinal cube position:")

        print(cube_pose)

        assert abs(
            cube_pose["position"][2] - 0.05
        ) < 0.02

        print("Dynamic object physics: PASS")

        print("\nSimulation statistics:")

        stats = engine.get_statistics()

        print("Steps:", stats.step_count)

        print(
            "Simulation time:",
            stats.simulation_time,
        )

        print(
            "Steps per second:",
            stats.steps_per_second,
        )

        print(
            "Realtime factor:",
            stats.realtime_factor,
        )

        print("\nResetting entire scene...")

        engine.reset()

        reset_state = engine.get_state()

        np.testing.assert_allclose(
            reset_state.qpos,
            initial_state.qpos,
        )

        np.testing.assert_allclose(
            reset_state.qvel,
            initial_state.qvel,
        )

        np.testing.assert_allclose(
            reset_state.ctrl,
            initial_state.ctrl,
        )

        assert reset_state.time == 0.0

        assert engine.step_count == 0

        print("Combined reset: PASS")

        print("\n" + "=" * 70)
        print("MULTI-ROBOT DEMONSTRATION PASSED")
        print("=" * 70)


if __name__ == "__main__":

    main()
