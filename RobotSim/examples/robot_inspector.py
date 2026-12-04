import argparse
from pathlib import Path

import numpy as np

from robotsim.configuration import ConfigLoader

from robotsim.physics import (
    create_physics_backend,
)


ROOT = Path(__file__).resolve().parents[1]


def inspect_robot(config_path: str) -> None:

    config = ConfigLoader(ROOT).load(config_path)

    backend = create_physics_backend(config)

    try:

        info = backend.get_model_info()
        metadata = backend.get_model_metadata()
        state = backend.get_state()

        print("\n" + "=" * 90)
        print(f"ROBOT INSPECTOR: {info.name}")
        print("=" * 90)

        print(f"Bodies:       {info.body_count}")
        print(f"Joints:       {info.joint_count}")
        print(f"DOF:          {info.dof_count}")
        print(f"Actuators:    {info.actuator_count}")
        print(f"Geometries:   {info.geometry_count}")
        print(f"Sensors:      {info.sensor_count}")
        print(f"Keyframes:    {len(metadata.keyframes)}")

        print(
            f"Initial pose: "
            f"{config.robot.initial_keyframe}"
        )

        print("\nJOINTS")
        print("-" * 90)

        print(
            f"{'ID':<4}"
            f"{'Name':<24}"
            f"{'Type':<13}"
            f"{'Qpos':<7}"
            f"{'DOF':<7}"
            f"{'Limits':<24}"
        )

        for joint in metadata.joints:

            limits = (
                f"[{joint.position_range[0]:.4f}, "
                f"{joint.position_range[1]:.4f}]"
                if joint.position_range is not None
                else "Unlimited"
            )

            print(
                f"{joint.id:<4}"
                f"{joint.name:<24}"
                f"{joint.type.value:<13}"
                f"{joint.qpos_address:<7}"
                f"{joint.dof_count:<7}"
                f"{limits:<24}"
            )

        print("\nACTUATORS")
        print("-" * 90)

        print(
            f"{'ID':<4}"
            f"{'Name':<20}"
            f"{'Transmission':<18}"
            f"{'Target':<24}"
            f"{'Control range':<24}"
        )

        for actuator in metadata.actuators:

            limits = (
                f"[{actuator.control_range[0]:.4f}, "
                f"{actuator.control_range[1]:.4f}]"
                if actuator.control_range is not None
                else "Unlimited"
            )

            print(
                f"{actuator.id:<4}"
                f"{actuator.name:<20}"
                f"{actuator.transmission.value:<18}"
                f"{str(actuator.target_name):<24}"
                f"{limits:<24}"
            )

        print("\nBODY HIERARCHY")
        print("-" * 90)

        children = {}

        for body in metadata.bodies:

            children.setdefault(
                body.parent_id,
                [],
            ).append(body)

        def print_tree(parent_id=None, depth=0):

            for body in children.get(parent_id, []):

                indent = "    " * depth

                print(
                    f"{indent}{body.name} "
                    f"(mass={body.mass:.4f} kg)"
                )

                print_tree(
                    body.id,
                    depth + 1,
                )

        print_tree()

        print("\nKEYFRAMES")
        print("-" * 90)

        for keyframe in metadata.keyframes:

            print(f"Name:    {keyframe.name}")
            print(f"Qpos:    {keyframe.qpos}")
            print(f"Control: {keyframe.control}")

        print("\nINITIAL STATE")
        print("-" * 90)

        print(f"Time:    {state.time:.6f}")
        print(f"Qpos:    {state.qpos}")
        print(f"Qvel:    {state.qvel}")
        print(f"Control: {state.ctrl}")

        print("\nINITIAL JOINT LIMIT VALIDATION")
        print("-" * 90)

        valid = True

        for joint in metadata.joints:

            if (
                not joint.is_scalar
                or joint.position_range is None
            ):
                continue

            value = state.qpos[
                joint.qpos_address
            ]

            lower, upper = joint.position_range

            within_limits = (
                lower - 1e-9
                <= value
                <= upper + 1e-9
            )

            valid &= within_limits

            print(
                f"{joint.name:<24}"
                f"{value:>10.5f}    "
                f"{'PASS' if within_limits else 'FAIL'}"
            )

        if config.robot.initial_keyframe is not None:

            keyframe = metadata.get_keyframe(
                config.robot.initial_keyframe
            )

            assert np.allclose(
                state.qpos,
                keyframe.qpos,
            )

            assert np.allclose(
                state.ctrl,
                keyframe.control,
            )

            print("\nKeyframe initialisation: PASS")

        print(
            f"Joint limit validation: "
            f"{'PASS' if valid else 'FAIL'}"
        )

        if not valid:
            raise RuntimeError(
                "Initial joint limit validation failed"
            )

    finally:

        backend.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/simulation.yaml",
    )

    args = parser.parse_args()

    inspect_robot(args.config)


if __name__ == "__main__":
    main()
