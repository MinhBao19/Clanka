from dataclasses import replace
from pathlib import Path

import pytest

from robotsim.configuration import ConfigLoader
from robotsim.core import SimulationEngine
from robotsim.entities import Entity, EntityType
from robotsim.physics import ModelMetadata
from robotsim.robots.metadata import scope_robot_metadata
from robotsim.robots.actuator_mapping import ActuatorMapper


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source_metadata():

    config = ConfigLoader(ROOT).load()

    with SimulationEngine(config) as engine:

        yield engine.get_model_metadata()


@pytest.fixture
def scoped_data(source_metadata):

    prefix = "panda_2/"

    def qualify(name):

        if name is None:
            return None

        return prefix + name

    joints = tuple(
        replace(
            joint,
            id=joint.id + 9,
            name=qualify(joint.name),
            body_id=joint.body_id + 11,
            body_name=qualify(joint.body_name),
            qpos_address=joint.qpos_address + 9,
            qvel_address=joint.qvel_address + 9,
        )
        for joint in source_metadata.joints
    )

    actuators = tuple(
        replace(
            actuator,
            id=actuator.id + 8,
            name=qualify(actuator.name),
            target_name=qualify(actuator.target_name),
            joint_id=(
                actuator.joint_id + 9
                if actuator.joint_id is not None
                else None
            ),
            joint_name=qualify(actuator.joint_name),
        )
        for actuator in source_metadata.actuators
    )

    bodies = tuple(
        replace(
            body,
            id=body.id + 11,
            name=qualify(body.name),
            parent_id=(
                body.parent_id + 11
                if body.parent_id not in (None, 0)
                else 0
            ),
            parent_name=(
                qualify(body.parent_name)
                if body.parent_id not in (None, 0)
                else "world"
            ),
            joint_ids=tuple(
                joint_id + 9
                for joint_id in body.joint_ids
            ),
        )
        for body in source_metadata.bodies
        if body.id != 0
    )

    metadata = ModelMetadata(
        name="test_workspace",
        joints=joints,
        actuators=actuators,
        bodies=bodies,
        keyframes=(),
    )

    entity = Entity(
        name="panda_2",
        type=EntityType.ROBOT,
        namespace=prefix,
        joint_names=tuple(
            joint.name for joint in joints
        ),
        actuator_names=tuple(
            actuator.name for actuator in actuators
        ),
        body_names=tuple(
            body.name for body in bodies
        ),
        root_body_name=prefix + "link0",
    )

    return metadata, entity


@pytest.fixture
def scoped_metadata(scoped_data):

    metadata, entity = scoped_data

    return scope_robot_metadata(metadata, entity)


def test_scoped_name(scoped_metadata):

    assert scoped_metadata.name == "panda_2"


def test_local_joint_names(scoped_metadata):

    assert scoped_metadata.get_joint("joint1")


def test_local_actuator_names(scoped_metadata):

    assert scoped_metadata.get_actuator("actuator1")


def test_local_body_names(scoped_metadata):

    assert scoped_metadata.get_body("link0")


def test_joint_id_preserved(scoped_metadata):

    assert scoped_metadata.get_joint("joint1").id == 9


def test_qpos_address_preserved(scoped_metadata):

    joint = scoped_metadata.get_joint("joint1")

    assert joint.qpos_address == 9


def test_qvel_address_preserved(scoped_metadata):

    joint = scoped_metadata.get_joint("joint1")

    assert joint.qvel_address == 9


def test_actuator_id_preserved(scoped_metadata):

    actuator = scoped_metadata.get_actuator("actuator1")

    assert actuator.id == 8


def test_actuator_joint_reference(scoped_metadata):

    actuator = scoped_metadata.get_actuator("actuator1")

    joint = scoped_metadata.get_joint("joint1")

    assert actuator.joint_id == joint.id

    assert actuator.joint_name == joint.name


def test_root_body(scoped_metadata):

    root = scoped_metadata.get_body("link0")

    assert root.parent_id is None

    assert root.parent_name is None


def test_joint_body_reference(scoped_metadata):

    for joint in scoped_metadata.joints:

        body = scoped_metadata.get_body(joint.body_name)

        assert body.id == joint.body_id


def test_global_name_rejected(scoped_metadata):

    with pytest.raises(KeyError):

        scoped_metadata.get_joint("panda_2/joint1")


def test_other_robot_name_rejected(scoped_metadata):

    with pytest.raises(KeyError):

        scoped_metadata.get_joint("panda_1/joint1")


def test_keyframes_not_exposed(scoped_metadata):

    assert scoped_metadata.keyframes == ()


def test_position_mapping(scoped_metadata):

    mapper = ActuatorMapper(scoped_metadata)

    assert len(mapper.controllable_joint_names) == 7

    mapping = mapper.get_position_mapping("joint1")

    assert mapping.actuator.id == 8

    assert mapping.joint.qpos_address == 9

    assert mapping.to_control(0.1) == pytest.approx(0.1)


def test_gripper_preserved(scoped_metadata):

    actuator = scoped_metadata.get_actuator("actuator8")

    assert actuator.id == 15

    assert actuator.joint_id is None

    assert actuator.control_range == (0.0, 255.0)


def test_non_robot_entity_rejected(scoped_data):

    metadata, _ = scoped_data

    entity = Entity(
        name="cube",
        type=EntityType.OBJECT,
    )

    with pytest.raises(ValueError):

        scope_robot_metadata(metadata, entity)


def test_original_metadata_unchanged(scoped_data):

    metadata, entity = scoped_data

    scope_robot_metadata(metadata, entity)

    assert metadata.get_joint("panda_2/joint1")

    with pytest.raises(KeyError):

        metadata.get_joint("joint1")
