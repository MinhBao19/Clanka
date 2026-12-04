from abc import ABC, abstractmethod
from collections.abc import Sequence

from robotsim.physics.metadata import ModelMetadata

from robotsim.kinematics.backend import (
    KinematicsContext,
)

from robotsim.kinematics.exceptions import (
    UnsupportedKinematicsError,
)

from robotsim.physics.state import (
    ModelInfo,
    PhysicsState,
)

from robotsim.scenes import Scene

from robotsim.rendering import RenderingScene

class PhysicsBackend(ABC):
    """Common interface for RobotSim physics engines."""

    @property
    @abstractmethod
    def timestep(self) -> float:
        pass

    @property
    @abstractmethod
    def time(self) -> float:
        pass

    @abstractmethod
    def step(self, steps: int = 1) -> None:
        pass

    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def forward(self) -> None:
        pass

    @abstractmethod
    def get_state(self) -> PhysicsState:
        pass

    @abstractmethod
    def get_model_info(self) -> ModelInfo:
        pass

    @abstractmethod
    def get_model_metadata(self) -> ModelMetadata:
        pass

    @abstractmethod
    def set_control(
        self,
        control: Sequence[float],
    ) -> None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass

    @abstractmethod
    def get_scene(self) -> Scene:
        """Return the logical scene represented by this backend."""
        raise NotImplementedError

    @abstractmethod
    def get_rendering_scene(self) -> RenderingScene:
        """
        Return the static rendering representation
        of the current compiled scene.

        Rendering assets may be initialised lazily.
        """
        raise NotImplementedError

    def create_kinematics_context(
        self,
        metadata: ModelMetadata,
    ) -> KinematicsContext:
        """
        Capture an independent kinematics context.

        Backends may implement this capability
        without changing their simulation interface.
        """

        raise UnsupportedKinematicsError(
            "This physics backend does not "
            "support independent kinematics"
        )