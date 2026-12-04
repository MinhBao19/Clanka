from dataclasses import fields
from math import isfinite

from fastapi import (
    APIRouter,
    HTTPException,
)

from robotsim.core import SimulationEngine

from robotsim.kinematics import (
    IKMode,
    IKOptions,
    UnsupportedKinematicsError,
)

from .kinematics_schemas import (
    ForwardKinematicsRequest,
    ForwardAllKinematicsRequest,
    JacobianRequest,
    InverseKinematicsRequest,
)

from .serialization import to_jsonable


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def _normalise_json(value):
    """
    Replace non-finite floating-point diagnostics with null.

    JSON does not support NaN or infinity.
    """

    if isinstance(value, float):

        if not isfinite(value):
            return None

        return value

    if isinstance(value, dict):

        return {
            key: _normalise_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            _normalise_json(item)
            for item in value
        ]

    return value


def _serialize(value):

    return _normalise_json(
        to_jsonable(value)
    )


def _get_tool(request):

    if request.tool is None:
        return None

    return request.tool.to_pose()


def _build_ik_options(request):

    if request.options is None:
        return IKOptions()

    parameters = request.options.model_dump(
        exclude_none=True,
    )

    if "mode" in parameters:

        parameters["mode"] = IKMode(
            parameters["mode"]
        )

    return IKOptions(**parameters)


def _unsupported(exc):

    return HTTPException(
        status_code=501,
        detail=str(exc),
    )


# ---------------------------------------------------------
# Router
# ---------------------------------------------------------

def create_kinematics_router(
    engine: SimulationEngine,
) -> APIRouter:

    router = APIRouter(
        prefix="/robots/{name}/kinematics",
        tags=["Kinematics"],
    )

    # -----------------------------------------------------
    # Capabilities
    # -----------------------------------------------------

    @router.get("")
    def get_kinematics_capabilities(
        name: str,
    ):

        robot = engine.get_robot(name)

        try:

            context = robot.create_kinematics_context()

        except UnsupportedKinematicsError as exc:

            raise _unsupported(exc) from exc

        scalar_joints = [

            joint.name

            for joint in robot.metadata.joints

            if joint.is_scalar
        ]

        default_ik_joints = [

            joint_name

            for joint_name in (
                robot.controllable_joint_names
            )

            if joint_name in scalar_joints
        ]

        defaults = IKOptions()

        return {

            "robot_name": name,

            "snapshot_time": context.snapshot_time,

            "operations": [

                "forward_kinematics",

                "forward_all",

                "jacobian",

                "inverse_kinematics",
            ],

            "body_names": list(
                context.body_names
            ),

            "joint_names": list(
                context.joint_names
            ),

            "scalar_joint_names": scalar_joints,

            "controllable_joint_names": list(
                robot.controllable_joint_names
            ),

            "default_ik_joint_names": (
                default_ik_joints
            ),

            "reference_frames": {

                "world": None,

                "robot_bodies": list(
                    context.body_names
                ),
            },

            "coordinate_system": {

                "handedness": "right",

                "up_axis": "z",

                "length_unit": "metre",

                "angle_unit": "radian",

                "quaternion_order": "xyzw",

                "native_joint_quaternion_order": "wxyz",
            },

            "jacobian": {

                "row_order": [

                    "vx",
                    "vy",
                    "vz",

                    "wx",
                    "wy",
                    "wz",
                ],

                "default_joint_selection": (
                    "all_robot_joints"
                ),

                "multi_dof_supported": True,
            },

            "inverse_kinematics": {

                "solver": "damped_least_squares",

                "modes": [

                    mode.value

                    for mode in IKMode
                ],

                "scalar_joints_only": True,

                "joint_limits_supported": True,

                "collision_aware": False,

                "default_options": _serialize(
                    defaults
                ),

                "available_option_names": [

                    field.name

                    for field in fields(defaults)
                ],

                "maximum_api_iterations": 1000,
            },

            "tool_offsets_supported": True,

            "modifies_simulation": False,
        }

    # -----------------------------------------------------
    # Forward kinematics
    # -----------------------------------------------------

    @router.post("/fk")
    def forward_kinematics(
        name: str,
        request: ForwardKinematicsRequest,
    ):

        robot = engine.get_robot(name)

        try:

            result = robot.forward_kinematics(

                body=request.body,

                joint_positions=(
                    request.joint_positions
                ),

                reference_body=(
                    request.reference_body
                ),

                tool=_get_tool(request),

                enforce_limits=(
                    request.enforce_limits
                ),
            )

        except UnsupportedKinematicsError as exc:

            raise _unsupported(exc) from exc

        return _serialize(result)

    # -----------------------------------------------------
    # All body poses
    # -----------------------------------------------------

    @router.post("/fk/all")
    def forward_all(
        name: str,
        request: ForwardAllKinematicsRequest,
    ):

        robot = engine.get_robot(name)

        try:

            context = (
                robot.create_kinematics_context()
            )

            poses = context.forward_all(

                joint_positions=(
                    request.joint_positions
                ),

                reference_body=(
                    request.reference_body
                ),

                enforce_limits=(
                    request.enforce_limits
                ),
            )

        except UnsupportedKinematicsError as exc:

            raise _unsupported(exc) from exc

        return {

            "robot_name": name,

            "reference_body": (
                request.reference_body
            ),

            "snapshot_time": (
                context.snapshot_time
            ),

            "poses": _serialize(poses),
        }

    # -----------------------------------------------------
    # Jacobian
    # -----------------------------------------------------

    @router.post("/jacobian")
    def calculate_jacobian(
        name: str,
        request: JacobianRequest,
    ):

        robot = engine.get_robot(name)

        try:

            result = robot.jacobian(

                body=request.body,

                joint_positions=(
                    request.joint_positions
                ),

                joint_names=request.joint_names,

                reference_body=(
                    request.reference_body
                ),

                tool=_get_tool(request),

                enforce_limits=(
                    request.enforce_limits
                ),
            )

        except UnsupportedKinematicsError as exc:

            raise _unsupported(exc) from exc

        payload = _serialize(result)

        payload["matrix"] = _serialize(result.matrix)

        payload["shape"] = list(result.shape)

        payload["joint_names"] = list(result.joint_names)

        payload["dof_count"] = result.dof_count

        payload["diagnostics"] = {
            "full": _serialize(
                result.diagnostics(component="full")
            ),
            "linear": _serialize(
                result.diagnostics(component="linear")
            ),
            "angular": _serialize(
                result.diagnostics(component="angular")
            ),
        }

        return payload

    # -----------------------------------------------------
    # Inverse kinematics
    # -----------------------------------------------------

    @router.post("/ik")
    def inverse_kinematics(
        name: str,
        request: InverseKinematicsRequest,
    ):

        robot = engine.get_robot(name)

        options = _build_ik_options(request)

        try:

            result = robot.inverse_kinematics(

                body=request.body,

                target=request.target.to_pose(),

                joint_names=request.joint_names,

                initial_positions=(
                    request.initial_positions
                ),

                reference_body=(
                    request.reference_body
                ),

                tool=_get_tool(request),

                options=options,
            )

        except UnsupportedKinematicsError as exc:

            raise _unsupported(exc) from exc

        payload = _serialize(result)

        payload["success"] = result.success

        payload["elapsed_ms"] = result.elapsed_ms

        return payload

    return router
