from robotsim.configuration.schema import RobotSimConfig
from robotsim.physics.backend import PhysicsBackend
from robotsim.physics.mujoco_backend import MuJoCoBackend


def create_physics_backend(
    config: RobotSimConfig,
) -> PhysicsBackend:

    backend_name = config.physics.backend

    if backend_name == "mujoco":
        return MuJoCoBackend(config)

    raise ValueError(
        f"Unsupported physics backend: {backend_name}"
    )
