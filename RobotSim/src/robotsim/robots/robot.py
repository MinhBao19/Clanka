from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from robotsim.robots.actuator_mapping import (
    ActuatorMapper,
)

from robotsim.robots.commands import (
    build_actuator_command,
    build_joint_position_command,
)

from robotsim.robots.state import (
    ActuatorState,
    BodyPose,
    JointState,
    JointValue,
    RobotState,
    build_robot_state,
)

from robotsim.entities import Entity

from robotsim.robots.metadata import (
    scope_robot_metadata,
)

from robotsim.kinematics.backend import (
    KinematicsContext,
)

from robotsim.kinematics.types import (
    Pose,
    JointValue,
    ForwardKinematicsResult,
)

from robotsim.kinematics.jacobian import (
    JacobianResult,
)

from robotsim.kinematics.inverse import (
    IKOptions,
    IKResult,
)

from robotsim.kinematics.solvers import (
    DampedLeastSquaresSolver,
)


if TYPE_CHECKING:

    from robotsim.core.engine import (
        SimulationEngine,
    )


class Robot:

    def __init__(
        self,
        engine: SimulationEngine,
        entity: Entity | None = None,
    ):

        self._engine = engine

        self._entity = entity

        metadata = engine.get_model_metadata()

        if entity is None:

            self._metadata = metadata

        else:

            self._metadata = scope_robot_metadata(
                metadata,
                entity,
            )

        self._mapper = ActuatorMapper(
            self._metadata
        )

    @property
    def entity(self) -> Entity | None:

        return self._entity

    @property
    def namespace(self) -> str:

        if self._entity is None:
            return ""

        return self._entity.namespace

    @property
    def name(self) -> str:

        return self._metadata.name

    @property
    def metadata(self):

        return self._metadata

    @property
    def joint_names(
        self,
    ) -> tuple[str, ...]:

        return tuple(
            joint.name
            for joint in self._metadata.joints
        )

    @property
    def actuator_names(
        self,
    ) -> tuple[str, ...]:

        return tuple(
            actuator.name
            for actuator in self._metadata.actuators
        )

    @property
    def body_names(
        self,
    ) -> tuple[str, ...]:

        return tuple(
            body.name
            for body in self._metadata.bodies
        )

    @property
    def controllable_joint_names(
        self,
    ) -> tuple[str, ...]:

        return (
            self._mapper.controllable_joint_names
        )

    def get_state(self) -> RobotState:

        state = self._engine.get_state()

        return build_robot_state(
            self._metadata,
            state,
        )

    def get_joint_state(
        self,
        name: str,
    ) -> JointState:

        self._metadata.get_joint(name)

        return self.get_state().joints[name]

    def get_joint_position(
        self,
        name: str,
    ) -> JointValue:

        return self.get_joint_state(
            name
        ).position

    def get_joint_velocity(
        self,
        name: str,
    ) -> JointValue:

        return self.get_joint_state(
            name
        ).velocity

    def get_joint_acceleration(
        self,
        name: str,
    ) -> JointValue:

        return self.get_joint_state(
            name
        ).acceleration

    def get_joint_positions(
        self,
    ) -> dict[str, JointValue]:

        state = self.get_state()

        return {
            name: joint.position
            for name, joint in state.joints.items()
        }

    def get_joint_velocities(
        self,
    ) -> dict[str, JointValue]:

        state = self.get_state()

        return {
            name: joint.velocity
            for name, joint in state.joints.items()
        }

    def get_actuator_state(
        self,
        name: str,
    ) -> ActuatorState:

        self._metadata.get_actuator(name)

        return self.get_state().actuators[name]

    def get_actuator_control(
        self,
        name: str,
    ) -> float:

        return self.get_actuator_state(
            name
        ).control

    def get_actuator_force(
        self,
        name: str,
    ) -> float:

        return self.get_actuator_state(
            name
        ).force

    def get_body_pose(
        self,
        name: str,
    ) -> BodyPose:

        self._metadata.get_body(name)

        return self.get_state().bodies[name]

    def create_kinematics_context(
        self,
    ) -> KinematicsContext:
        """
        Capture an independent kinematics context
        for this robot.
        """

        return self._engine.create_kinematics_context(
            self.name
        )

    def forward_kinematics(
        self,
        body: str,
        joint_positions: Mapping[str, JointValue] | None = None,
        *,
        reference_body: str | None = None,
        tool: Pose | None = None,
        enforce_limits: bool = True,
    ) -> ForwardKinematicsResult:
        """
        Evaluate a hypothetical body or tool pose.

        This method does not modify the robot's
        actual joint positions or actuator commands.
        """

        context = self.create_kinematics_context()

        return context.forward(
            body=body,
            joint_positions=joint_positions,
            reference_body=reference_body,
            tool=tool,
            enforce_limits=enforce_limits,
        )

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
        Calculate a Cartesian Jacobian without
        modifying the live simulation.
        """

        context = self.create_kinematics_context()

        return context.jacobian(
            body=body,
            joint_positions=joint_positions,
            joint_names=joint_names,
            reference_body=reference_body,
            tool=tool,
            enforce_limits=enforce_limits,
        )

    def inverse_kinematics(
        self,
        body: str,
        target: Pose,
        *,
        joint_names: Sequence[str] | None = None,
        initial_positions: Mapping[str, float] | None = None,
        reference_body: str | None = None,
        tool: Pose | None = None,
        options: IKOptions | None = None,
    ) -> IKResult:
        """
        Solve a Cartesian inverse kinematics problem.

        The returned configuration is hypothetical.
        No actuator commands are issued.
        """

        if joint_names is None:

            joint_names = tuple(
                name
                for name in self.controllable_joint_names
                if self.metadata.get_joint(name).is_scalar
            )

        context = self.create_kinematics_context()

        solver = DampedLeastSquaresSolver()

        return solver.solve(
            context,
            body,
            target,
            joint_names=joint_names,
            initial_positions=initial_positions,
            reference_body=reference_body,
            tool=tool,
            options=options,
        )

    def set_joint_position(
        self,
        name: str,
        value: float,
    ) -> None:

        self.set_joint_positions({
            name: value,
        })

    def set_joint_positions(
        self,
        commands: Mapping[str, float],
    ) -> None:

        commands = dict(commands)

        def update(state):

            return build_joint_position_command(
                self._mapper,
                state,
                commands,
            )

        self._engine.update_control(
            update
        )

    def set_actuator_control(
        self,
        name: str,
        value: float,
    ) -> None:

        self.set_actuator_controls({
            name: value,
        })

    def set_actuator_controls(
        self,
        commands: Mapping[str, float],
    ) -> None:

        commands = dict(commands)

        def update(state):

            return build_actuator_command(
                self._metadata,
                state,
                commands,
            )

        self._engine.update_control(
            update
        )

    def hold_position(self) -> None:

        def update(state):

            commands = {}

            for name in (
                self.controllable_joint_names
            ):

                joint = self._metadata.get_joint(
                    name
                )

                commands[name] = float(
                    state.qpos[
                        joint.qpos_address
                    ]
                )

            return build_joint_position_command(
                self._mapper,
                state,
                commands,
            )

        self._engine.update_control(
            update
        )