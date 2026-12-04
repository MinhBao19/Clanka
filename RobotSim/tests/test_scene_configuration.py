from pathlib import Path

import pytest

from pydantic import ValidationError

from robotsim.configuration import ConfigLoader

from robotsim.configuration.schema import (
    RobotSimConfig,
    SceneConfig,
    SceneRobotConfig,
    SceneObjectConfig,
)


ROOT = Path(__file__).resolve().parents[1]


def test_load_multi_robot_config():

    config = ConfigLoader(ROOT).load(
        "configs/multi_robot.yaml"
    )

    assert config.robot is None

    assert config.scene is not None

    assert len(config.scene.robots) == 3

    assert len(config.scene.objects) == 1


def test_legacy_configuration():

    config = ConfigLoader(ROOT).load()

    assert config.robot is not None

    assert config.scene is None


def test_missing_model_source():

    with pytest.raises(ValidationError):

        RobotSimConfig()


def test_multiple_model_sources():

    config = ConfigLoader(ROOT).load()

    data = config.model_dump()

    data["scene"] = {"name": "workspace"}

    with pytest.raises(ValidationError):

        RobotSimConfig.model_validate(data)


def test_duplicate_robot_names():

    robot = SceneRobotConfig(
        name="panda",
        model_path="panda.xml",
    )

    with pytest.raises(ValidationError):

        SceneConfig(
            robots=[robot, robot]
        )


def test_duplicate_entity_names():

    robot = SceneRobotConfig(
        name="entity",
        model_path="panda.xml",
    )

    obj = SceneObjectConfig(
        name="entity",
        size=(0.1, 0.1, 0.1),
    )

    with pytest.raises(ValidationError):

        SceneConfig(
            robots=[robot],
            objects=[obj],
        )


@pytest.mark.parametrize(
    "name",
    ["world", "floor", "overhead"],
)
def test_reserved_names(name):

    obj = SceneObjectConfig(
        name=name,
        size=(0.1, 0.1, 0.1),
    )

    with pytest.raises(ValidationError):

        SceneConfig(objects=[obj])


@pytest.mark.parametrize(
    "shape,size",
    [
        ("box", (0.1, 0.1, 0.1)),
        ("sphere", (0.1,)),
        ("cylinder", (0.1, 0.2)),
        ("capsule", (0.1, 0.2)),
    ],
)
def test_valid_object_dimensions(shape, size):

    obj = SceneObjectConfig(
        name="object",
        type=shape,
        size=size,
    )

    assert obj.size == size


@pytest.mark.parametrize(
    "shape,size",
    [
        ("box", (0.1, 0.1)),
        ("sphere", (0.1, 0.1)),
        ("cylinder", (0.1,)),
        ("capsule", (0.1,)),
        ("box", (0.0, 0.1, 0.1)),
        ("sphere", (-0.1,)),
        ("sphere", (float("inf"),)),
        ("sphere", (float("nan"),)),
    ],
)
def test_invalid_object_dimensions(shape, size):

    with pytest.raises(ValidationError):

        SceneObjectConfig(
            name="object",
            type=shape,
            size=size,
        )


def test_orientation_normalisation():

    robot = SceneRobotConfig(
        name="panda",
        model_path="panda.xml",
        orientation=(0.0, 0.0, 0.0, 2.0),
    )

    assert robot.orientation == (
        0.0, 0.0, 0.0, 1.0
    )


def test_invalid_orientation():

    with pytest.raises(ValidationError):

        SceneRobotConfig(
            name="panda",
            model_path="panda.xml",
            orientation=(0.0, 0.0, 0.0, 0.0),
        )


def test_multi_robot_save_reload(tmp_path):

    loader = ConfigLoader(ROOT)

    config = loader.load(
        "configs/multi_robot.yaml"
    )

    path = loader.save(
        config,
        tmp_path / "scene.yaml",
    )

    restored = loader.load(path)

    assert restored == config
