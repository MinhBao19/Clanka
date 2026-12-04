from dataclasses import FrozenInstanceError

import pytest

from robotsim.entities import (
    Entity,
    EntityType,
    EntityValidationError,
)


def test_entity_creation():

    entity = Entity(
        name="panda_1",
        type=EntityType.ROBOT,
    )

    assert entity.name == "panda_1"
    assert entity.type == EntityType.ROBOT
    assert entity.id


def test_unique_entity_ids():

    first = Entity("robot_1", EntityType.ROBOT)

    second = Entity("robot_2", EntityType.ROBOT)

    assert first.id != second.id


def test_default_position():

    entity = Entity("robot", EntityType.ROBOT)

    assert entity.position == (0.0, 0.0, 0.0)


def test_default_orientation():

    entity = Entity("robot", EntityType.ROBOT)

    assert entity.orientation == (0.0, 0.0, 0.0, 1.0)


def test_orientation_normalisation():

    entity = Entity(
        name="robot",
        type=EntityType.ROBOT,
        orientation=(0.0, 0.0, 0.0, 2.0),
    )

    assert entity.orientation == (0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "robot 1",
        "robot/1",
        "1robot",
        "robot!",
    ],
)
def test_invalid_entity_names(name):

    with pytest.raises(EntityValidationError):

        Entity(name, EntityType.ROBOT)


@pytest.mark.parametrize(
    "position",
    [
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0),
        (float("inf"), 0.0, 0.0),
    ],
)
def test_invalid_positions(position):

    with pytest.raises(EntityValidationError):

        Entity(
            name="robot",
            type=EntityType.ROBOT,
            position=position,
        )


@pytest.mark.parametrize(
    "orientation",
    [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0, 1.0),
        (float("inf"), 0.0, 0.0, 1.0),
    ],
)
def test_invalid_orientations(orientation):

    with pytest.raises(EntityValidationError):

        Entity(
            name="robot",
            type=EntityType.ROBOT,
            orientation=orientation,
        )


def test_entity_immutable():

    entity = Entity("robot", EntityType.ROBOT)

    with pytest.raises(FrozenInstanceError):

        entity.name = "other_robot"


def test_namespace_qualification():

    entity = Entity(
        name="panda_1",
        type=EntityType.ROBOT,
        namespace="panda_1/",
    )

    assert entity.qualify_name("joint1") == "panda_1/joint1"


def test_namespace_local_name():

    entity = Entity(
        name="panda_1",
        type=EntityType.ROBOT,
        namespace="panda_1/",
    )

    assert entity.local_name("panda_1/joint1") == "joint1"


def test_wrong_namespace():

    entity = Entity(
        name="panda_1",
        type=EntityType.ROBOT,
        namespace="panda_1/",
    )

    with pytest.raises(EntityValidationError):

        entity.local_name("panda_2/joint1")


def test_empty_namespace():

    entity = Entity("robot", EntityType.ROBOT)

    assert entity.qualify_name("joint1") == "joint1"

    assert entity.local_name("joint1") == "joint1"


def test_double_qualification_rejected():

    entity = Entity(
        name="robot",
        type=EntityType.ROBOT,
        namespace="robot/",
    )

    with pytest.raises(EntityValidationError):

        entity.qualify_name("robot/joint1")


def test_duplicate_joint_names():

    with pytest.raises(EntityValidationError):

        Entity(
            name="robot",
            type=EntityType.ROBOT,
            joint_names=("joint1", "joint1"),
        )


def test_root_body_validation():

    with pytest.raises(EntityValidationError):

        Entity(
            name="robot",
            type=EntityType.ROBOT,
            body_names=("link1",),
            root_body_name="missing",
        )


def test_valid_root_body():

    entity = Entity(
        name="robot",
        type=EntityType.ROBOT,
        body_names=("base", "link1"),
        root_body_name="base",
    )

    assert entity.root_body_name == "base"


def test_mutable_input_conversion():

    joints = ["joint1", "joint2"]

    entity = Entity(
        name="robot",
        type=EntityType.ROBOT,
        joint_names=joints,
    )

    joints.append("joint3")

    assert entity.joint_names == ("joint1", "joint2")


def test_invalid_namespace():

    with pytest.raises(EntityValidationError):

        Entity(
            name="robot",
            type=EntityType.ROBOT,
            namespace="robot",
        )


def test_invalid_entity_type():

    with pytest.raises(EntityValidationError):

        Entity(
            name="robot",
            type="unknown",
        )

