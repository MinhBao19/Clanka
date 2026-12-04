import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from robotsim.configuration import ConfigLoader
from robotsim.diagnostics import configure_logging
from robotsim.physics import create_physics_backend


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/simulation.yaml",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=100_000,
    )

    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be positive")

    config = ConfigLoader(ROOT).load(args.config)

    configure_logging(config.logging)

    physics = create_physics_backend(config)

    try:

        info = physics.get_model_info()

        print("\nMODEL INFORMATION")
        print("=" * 60)

        print(f"Name:        {info.name}")
        print(f"Timestep:    {info.timestep:.6f} s")
        print(f"Bodies:      {info.body_count}")
        print(f"Joints:      {info.joint_count}")
        print(f"Positions:   {info.position_count}")
        print(f"DOF:         {info.dof_count}")
        print(f"Actuators:   {info.actuator_count}")
        print(f"Geometries:  {info.geometry_count}")
        print(f"Sensors:     {info.sensor_count}")

        print("\nJOINTS")
        print("=" * 60)

        for index, name in enumerate(info.joint_names):
            print(f"{index:3d}: {name}")

        print("\nACTUATORS")
        print("=" * 60)

        for index, name in enumerate(info.actuator_names):
            print(f"{index:3d}: {name}")

        initial_state = physics.get_state()

        print("\nINITIAL STATE")
        print("=" * 60)

        print(f"Time: {initial_state.time:.6f}")
        print(f"qpos: {initial_state.qpos}")
        print(f"qvel: {initial_state.qvel}")

        physics.step(1000)
        physics.reset()

        start = perf_counter()

        physics.step(args.steps)

        elapsed = perf_counter() - start

        final_state = physics.get_state()

        print("\nFINAL STATE")
        print("=" * 60)

        print(f"Time:     {final_state.time:.6f}")
        print(f"qpos:     {final_state.qpos}")
        print(f"qvel:     {final_state.qvel}")
        print(f"Contacts: {final_state.contact_count}")

        print("\nPERFORMANCE")
        print("=" * 60)

        print(f"Steps:        {args.steps:,}")
        print(f"Wall time:    {elapsed:.6f} s")
        print(f"Sim time:     {final_state.time:.6f} s")

        print(
            f"Throughput:   "
            f"{args.steps / elapsed:,.0f} steps/s"
        )

        print(
            f"Step latency: "
            f"{elapsed / args.steps * 1e6:.2f} us"
        )

        print(
            f"RT factor:    "
            f"{final_state.time / elapsed:.2f}x"
        )

        physics.reset()

        reset_state = physics.get_state()

        assert reset_state.time == 0.0

        np.testing.assert_allclose(
            reset_state.qpos,
            initial_state.qpos,
        )

        np.testing.assert_allclose(
            reset_state.qvel,
            initial_state.qvel,
        )

        print("\nReset validation: PASS")
        print("Physics backend: PASS")

    finally:

        physics.close()


if __name__ == "__main__":
    main()
