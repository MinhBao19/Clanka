from pathlib import Path

from robotsim.configuration import ConfigLoader
from robotsim.diagnostics import (
    configure_logging,
    get_logger,
)


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:

    loader = ConfigLoader(ROOT)
    config = loader.load()

    configure_logging(config.logging)
    logger = get_logger("robotsim.demo")

    logger.info("RobotSim configuration loaded successfully")

    print("\nSimulation configuration")
    print("=" * 60)

    print(f"Name:             {config.simulation.name}")
    print(f"Mode:             {config.simulation.mode}")
    print(f"Timestep:         {config.simulation.timestep} s")
    print(
        f"Physics rate:     "
        f"{1 / config.simulation.timestep:.0f} Hz"
    )
    print(f"Realtime factor:  {config.simulation.realtime_factor}")

    print("\nPhysics configuration")
    print("=" * 60)

    print(f"Backend:          {config.physics.backend}")
    print(f"Gravity:          {config.physics.gravity}")
    print(f"Integrator:       {config.physics.integrator}")
    print(f"Solver:           {config.physics.solver}")
    print(f"Iterations:       {config.physics.solver_iterations}")

    print("\nRobot configuration")
    print("=" * 60)

    print(f"Robot:            {config.robot.name}")
    print(f"Model:            {config.robot.model_path}")
    print(f"Format:           {config.robot.model_format}")

    print("\nSubsystem configuration")
    print("=" * 60)

    print(f"Rendering:        {config.rendering.enabled}")
    print(f"Rendering FPS:    {config.rendering.fps}")
    print(f"Control rate:     {config.control.frequency} Hz")
    print(f"Telemetry rate:   {config.telemetry.frequency} Hz")

    print("\nConfiguration validation: PASS")


if __name__ == "__main__":
    main()
