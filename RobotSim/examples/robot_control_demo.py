import argparse
from pathlib import Path

import numpy as np

from robotsim.configuration import ConfigLoader

from robotsim.core import SimulationEngine

from robotsim.diagnostics import configure_logging


ROOT = Path(__file__).resolve().parents[1]


def print_positions(robot):

    positions = robot.get_joint_positions()

    for name, position in positions.items():

        if isinstance(position, float):

            print(
                f"{name:30s} "
                f"{position:12.6f}"
            )

        else:

            print(
                f"{name:30s} "
                f"{position}"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",

        default="configs/simulation.yaml",
    )

    args = parser.parse_args()

    config = ConfigLoader(ROOT).load(
        args.config
    )

    configure_logging(config.logging)

    config.simulation.mode = "fixed_step"

    config.simulation.max_steps = None

    with SimulationEngine(config) as engine:

        robot = engine.robot

        print("\n" + "=" * 70)

        print("ROBOT CONTROL DEMONSTRATION")

        print("=" * 70)

        print(f"\nRobot: {robot.name}")

        print(
            f"Joints: "
            f"{len(robot.joint_names)}"
        )

        print(
            f"Actuators: "
            f"{len(robot.actuator_names)}"
        )

        print(
            f"Position-controllable joints: "
            f"{len(robot.controllable_joint_names)}"
        )

        print("\nActuator capabilities:")

        for actuator in robot.metadata.actuators:

            print(
                f"{actuator.name:25s} "
                f"{actuator.capability.value:15s} "
                f"{actuator.transmission.value}"
            )

        print("\nInitial joint positions:")

        print_positions(robot)

        initial = robot.get_joint_positions()

        targets = {}

        for name in (
            robot.controllable_joint_names
        ):

            joint = robot.metadata.get_joint(
                name
            )

            target = initial[name] + 0.1

            if joint.position_range is not None:

                lower, upper = (
                    joint.position_range
                )

                target = float(
                    np.clip(
                        target,
                        lower,
                        upper,
                    )
                )

            targets[name] = target

        print("\nRequested joint targets:")

        for name, target in targets.items():

            print(
                f"{name:30s} "
                f"{target:12.6f}"
            )

        robot.set_joint_positions(
            targets
        )

        engine.step(1000)

        measured = robot.get_joint_positions()

        print("\nMeasured positions after 2 s:")

        print_positions(robot)

        errors = []

        print("\nTracking errors:")

        for name, target in targets.items():

            error = (
                target - measured[name]
            )

            errors.append(error)

            print(
                f"{name:30s} "
                f"{error:12.6f}"
            )

        rmse = np.sqrt(
            np.mean(
                np.square(errors)
            )
        )

        print(
            f"\nPosition tracking RMSE: "
            f"{rmse:.6f}"
        )

        assert np.isfinite(rmse)

        assert any(
            abs(
                measured[name]
                - initial[name]
            ) > 1e-4

            for name in targets
        )

        print("\nTesting hold position...")

        robot.hold_position()

        engine.step(500)

        print("Hold command applied.")

        print("\nResetting robot...")

        engine.reset()

        restored = robot.get_joint_positions()

        for name in initial:

            np.testing.assert_allclose(
                restored[name],

                initial[name],
            )

        print("Reset validation: PASS")

        print("\n" + "=" * 70)

        print("ROBOT CONTROL DEMONSTRATION PASSED")

        print("=" * 70)


if __name__ == "__main__":

    main()