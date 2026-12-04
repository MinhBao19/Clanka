from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from robotsim.kinematics.jacobian import (
    JacobianResult,
)

from robotsim.kinematics.exceptions import (
    UnsupportedKinematicsError,
)

from robotsim.kinematics.types import (
    Pose,
    JointValue,
    ForwardKinematicsResult,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robotsim.physics.metadata import JointInfo

class KinematicsContext(ABC):
    """
    Independent kinematics computation context.

    A context represents a captured simulation
    configuration and must not modify live physics.
    """

    @property
    @abstractmethod
    def robot_name(self) -> str:
        pass

    @property
    @abstractmethod
    def snapshot_time(self) -> float:
        pass

    @property
    @abstractmethod
    def body_names(self) -> tuple[str, ...]:
        pass

    @property
    @abstractmethod
    def joint_names(self) -> tuple[str, ...]:
        pass

    @abstractmethod
    def get_joint_positions(
        self,
    ) -> dict[str, float | tuple[float, ...]]:
        pass

    @abstractmethod
    def forward(
        self,
        body: str,
        joint_positions: Mapping[str, JointValue] | None = None,
        *,
        reference_body: str | None = None,
        tool: Pose | None = None,
        enforce_limits: bool = True,
    ) -> ForwardKinematicsResult:
        pass

    @abstractmethod
    def forward_all(
        self,
        joint_positions: Mapping[str, JointValue] | None = None,
        *,
        reference_body: str | None = None,
        enforce_limits: bool = True,
    ) -> dict[str, Pose]:
        pass

    def jacobian(
        self,
        body: str,
        joint_positions: Mapping[str, JointValue] | None = None,
        *,
        joint_names: Sequence[str] | None = None,
        reference_body: str | None = None,
        tool: Pose | None = None,
        enforce_limits: bool = True,
    ) -> JacobianResult:
        """
        Calculate a Cartesian geometric Jacobian.

        Row ordering:
            vx, vy, vz, wx, wy, wz

        Column ordering:
            Selected joints and their velocity DOFs.

        If joint_names is None, all robot joints
        are included in metadata order.
        """

        raise UnsupportedKinematicsError(
            "This kinematics backend does not "
            "support Cartesian Jacobians"
        )

    def get_joint_info(
        self,
        name: str,
    ) -> JointInfo:
        """
        Return metadata for a robot-local joint.
        """

        raise UnsupportedKinematicsError(
            "This context does not expose joint metadata"
        )
