import mujoco

from robotsim.physics.metadata import (
    ActuatorInfo,
    BodyInfo,
    JointInfo,
    JointType,
    KeyframeInfo,
    ModelMetadata,
    TransmissionType,
    ActuatorCapability,
)


JOINT_DIMENSIONS = {
    mujoco.mjtJoint.mjJNT_FREE: (7, 6),
    mujoco.mjtJoint.mjJNT_BALL: (4, 3),
    mujoco.mjtJoint.mjJNT_SLIDE: (1, 1),
    mujoco.mjtJoint.mjJNT_HINGE: (1, 1),
}


TRANSMISSION_TYPES = {
    mujoco.mjtTrn.mjTRN_JOINT:
        TransmissionType.JOINT,

    mujoco.mjtTrn.mjTRN_JOINTINPARENT:
        TransmissionType.JOINT_IN_PARENT,

    mujoco.mjtTrn.mjTRN_TENDON:
        TransmissionType.TENDON,

    mujoco.mjtTrn.mjTRN_SITE:
        TransmissionType.SITE,

    mujoco.mjtTrn.mjTRN_BODY:
        TransmissionType.BODY,

    mujoco.mjtTrn.mjTRN_SLIDERCRANK:
        TransmissionType.SLIDER_CRANK,
}


def float_tuple(values) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


def object_name(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    index: int,
    prefix: str,
) -> str:

    name = mujoco.mj_id2name(
        model,
        object_type,
        index,
    )

    if name is None:
        return f"{prefix}_{index}"

    return name


def extract_joints(
    model: mujoco.MjModel,
) -> tuple[JointInfo, ...]:

    joints = []

    for index in range(model.njnt):

        raw_type = int(model.jnt_type[index])

        limited = bool(model.jnt_limited[index])

        if raw_type == mujoco.mjtJoint.mjJNT_HINGE:

            joint_type = (
                JointType.REVOLUTE
                if limited
                else JointType.CONTINUOUS
            )

        elif raw_type == mujoco.mjtJoint.mjJNT_SLIDE:

            joint_type = JointType.PRISMATIC

        elif raw_type == mujoco.mjtJoint.mjJNT_BALL:

            joint_type = JointType.BALL

        elif raw_type == mujoco.mjtJoint.mjJNT_FREE:

            joint_type = JointType.FLOATING

        else:

            raise ValueError(
                f"Unsupported joint type: {raw_type}"
            )

        position_count, dof_count = (
            JOINT_DIMENSIONS[raw_type]
        )

        qpos_address = int(
            model.jnt_qposadr[index]
        )

        qvel_address = int(
            model.jnt_dofadr[index]
        )

        body_id = int(
            model.jnt_bodyid[index]
        )

        joints.append(
            JointInfo(
                id=index,

                name=object_name(
                    model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    index,
                    "joint",
                ),

                type=joint_type,

                body_id=body_id,

                body_name=object_name(
                    model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    body_id,
                    "body",
                ),

                qpos_address=qpos_address,
                qvel_address=qvel_address,

                position_count=position_count,
                dof_count=dof_count,

                axis=float_tuple(
                    model.jnt_axis[index]
                ),

                position=float_tuple(
                    model.jnt_pos[index]
                ),

                limited=limited,

                position_range=(
                    float_tuple(model.jnt_range[index])
                    if limited
                    else None
                ),

                default_position=float_tuple(
                    model.qpos0[
                        qpos_address:
                        qpos_address + position_count
                    ]
                ),
            )
        )

    return tuple(joints)


def detect_actuator_capability(
    model: mujoco.MjModel,
    index: int,
) -> ActuatorCapability:

    transmission = int(
        model.actuator_trntype[index]
    )

    if transmission != mujoco.mjtTrn.mjTRN_JOINT:
        return ActuatorCapability.GENERAL

    joint_id = int(
        model.actuator_trnid[index, 0]
    )

    if joint_id < 0:
        return ActuatorCapability.GENERAL

    joint_type = int(
        model.jnt_type[joint_id]
    )

    if joint_type not in (
        mujoco.mjtJoint.mjJNT_HINGE,
        mujoco.mjtJoint.mjJNT_SLIDE,
    ):
        return ActuatorCapability.GENERAL

    if (
        model.actuator_dyntype[index]
        != mujoco.mjtDyn.mjDYN_NONE
    ):
        return ActuatorCapability.GENERAL

    if (
        model.actuator_gaintype[index]
        != mujoco.mjtGain.mjGAIN_FIXED
    ):
        return ActuatorCapability.GENERAL

    gain = float(
        model.actuator_gainprm[index, 0]
    )

    gear = float(
        model.actuator_gear[index, 0]
    )

    if gain <= 0.0 or gear == 0.0:
        return ActuatorCapability.GENERAL

    bias_type = int(
        model.actuator_biastype[index]
    )

    if bias_type == mujoco.mjtBias.mjBIAS_NONE:
        return ActuatorCapability.TORQUE

    if bias_type != mujoco.mjtBias.mjBIAS_AFFINE:
        return ActuatorCapability.GENERAL

    _, position_bias, velocity_bias = (
        model.actuator_biasprm[index, :3]
    )

    if position_bias < 0.0 and velocity_bias <= 0.0:
        return ActuatorCapability.POSITION

    if position_bias == 0.0 and velocity_bias < 0.0:
        return ActuatorCapability.VELOCITY

    return ActuatorCapability.GENERAL


def extract_actuators(
    model: mujoco.MjModel,
) -> tuple[ActuatorInfo, ...]:

    actuators = []

    for index in range(model.nu):

        raw_transmission = int(
            model.actuator_trntype[index]
        )

        transmission = TRANSMISSION_TYPES.get(
            raw_transmission,
            TransmissionType.UNKNOWN,
        )

        target_ids = tuple(
            int(value)
            for value in model.actuator_trnid[index]
        )

        target_id = target_ids[0]

        target_name = None
        joint_id = None
        joint_name = None

        if transmission in (
            TransmissionType.JOINT,
            TransmissionType.JOINT_IN_PARENT,
        ):

            joint_id = target_id

            joint_name = object_name(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_id,
                "joint",
            )

            target_name = joint_name

        elif transmission == TransmissionType.TENDON:

            target_name = object_name(
                model,
                mujoco.mjtObj.mjOBJ_TENDON,
                target_id,
                "tendon",
            )

        elif transmission in (
            TransmissionType.SITE,
            TransmissionType.SLIDER_CRANK,
        ):

            target_name = object_name(
                model,
                mujoco.mjtObj.mjOBJ_SITE,
                target_id,
                "site",
            )

        elif transmission == TransmissionType.BODY:

            target_name = object_name(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                target_id,
                "body",
            )

        control_limited = bool(
            model.actuator_ctrllimited[index]
        )

        force_limited = bool(
            model.actuator_forcelimited[index]
        )

        actuators.append(
            ActuatorInfo(
                id=index,

                name=object_name(
                    model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    index,
                    "actuator",
                ),

                transmission=transmission,

                target_ids=target_ids,
                target_name=target_name,

                joint_id=joint_id,
                joint_name=joint_name,

                control_limited=control_limited,

                control_range=(
                    float_tuple(
                        model.actuator_ctrlrange[index]
                    )
                    if control_limited
                    else None
                ),

                force_limited=force_limited,

                force_range=(
                    float_tuple(
                        model.actuator_forcerange[index]
                    )
                    if force_limited
                    else None
                ),

                gear=float_tuple(
                    model.actuator_gear[index]
                ),

                gain_type=int(
                    model.actuator_gaintype[index]
                ),

                bias_type=int(
                    model.actuator_biastype[index]
                ),

                dynamics_type=int(
                    model.actuator_dyntype[index]
                ),

                gain_parameters=float_tuple(
                    model.actuator_gainprm[index]
                ),

                bias_parameters=float_tuple(
                    model.actuator_biasprm[index]
                ),

                dynamics_parameters=float_tuple(
                    model.actuator_dynprm[index]
                ),
                capability=detect_actuator_capability(
                    model,
                    index,
                ),
            )
        )

    return tuple(actuators)


def extract_bodies(
    model: mujoco.MjModel,
) -> tuple[BodyInfo, ...]:

    bodies = []

    for index in range(model.nbody):

        parent_id = (
            int(model.body_parentid[index])
            if index != 0
            else None
        )

        parent_name = (
            object_name(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                parent_id,
                "body",
            )
            if parent_id is not None
            else None
        )

        joint_address = int(
            model.body_jntadr[index]
        )

        joint_count = int(
            model.body_jntnum[index]
        )

        geometry_address = int(
            model.body_geomadr[index]
        )

        geometry_count = int(
            model.body_geomnum[index]
        )

        # MuJoCo uses WXYZ.
        # RobotSim uses XYZW.

        quaternion = model.body_quat[index]

        orientation = (
            float(quaternion[1]),
            float(quaternion[2]),
            float(quaternion[3]),
            float(quaternion[0]),
        )

        bodies.append(
            BodyInfo(
                id=index,

                name=object_name(
                    model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    index,
                    "body",
                ),

                parent_id=parent_id,
                parent_name=parent_name,

                mass=float(
                    model.body_mass[index]
                ),

                inertia=float_tuple(
                    model.body_inertia[index]
                ),

                position=float_tuple(
                    model.body_pos[index]
                ),

                orientation=orientation,

                joint_ids=tuple(
                    range(
                        joint_address,
                        joint_address + joint_count,
                    )
                ),

                geometry_ids=tuple(
                    range(
                        geometry_address,
                        geometry_address + geometry_count,
                    )
                ),
            )
        )

    return tuple(bodies)


def extract_keyframes(
    model: mujoco.MjModel,
) -> tuple[KeyframeInfo, ...]:

    keyframes = []

    for index in range(model.nkey):

        keyframes.append(
            KeyframeInfo(
                id=index,

                name=object_name(
                    model,
                    mujoco.mjtObj.mjOBJ_KEY,
                    index,
                    "keyframe",
                ),

                time=float(
                    model.key_time[index]
                ),

                qpos=float_tuple(
                    model.key_qpos[index]
                ),

                qvel=float_tuple(
                    model.key_qvel[index]
                ),

                control=float_tuple(
                    model.key_ctrl[index]
                ),

                activation=float_tuple(
                    model.key_act[index]
                ),
            )
        )

    return tuple(keyframes)


def extract_model_metadata(
    model: mujoco.MjModel,
    name: str,
) -> ModelMetadata:

    return ModelMetadata(
        name=name,

        joints=extract_joints(model),

        actuators=extract_actuators(model),

        bodies=extract_bodies(model),

        keyframes=extract_keyframes(model),
    )
