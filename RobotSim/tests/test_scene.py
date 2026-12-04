import pytest

from robotsim.entities import (
    Entity,
    EntityType,
    EntityNotFoundError,
    DuplicateEntityError,
    EntityTypeError,
)

from robotsim.scenes import (
    Scene,
    SceneValidationError,
)


@pytest.fixture
def scene():

    return Scene(
        name="test_workspace",
        entities=(
            Entity("panda_1", EntityType.ROBOT),
            Entity("ur5e_1", EntityType.ROBOT),
            Entity("cube_1", EntityType.OBJECT),
            Entity("floor", EntityType.ENVIRONMENT),
            Entity("camera_1", EntityType.CAMERA),
            Entity("light_1", EntityType.LIGHT),
            Entity("sensor_1", EntityType.SENSOR),
            Entity("frame_1", EntityType.FRAME),
        ),
    )


def test_empty_scene():

    scene = Scene("empty")

    assert scene.entity_count == 0

    assert scene.entities == ()


def test_scene_name(scene):

    assert scene.name == "test_workspace"


def test_scene_entity_count(scene):

    assert scene.entity_count == 8


def test_scene_robot_count(scene):

    assert len(scene.robots) == 2


def test_scene_objects(scene):

    assert len(scene.objects) == 1

    assert scene.objects[0].name == "cube_1"


def test_scene_environments(scene):

    assert scene.environments[0].name == "floor"


def test_scene_cameras(scene):

    assert scene.cameras[0].name == "camera_1"


def test_scene_lights(scene):

    assert scene.lights[0].name == "light_1"


def test_scene_sensors(scene):

    assert scene.sensors[0].name == "sensor_1"


def test_scene_frames(scene):

    assert scene.frames[0].name == "frame_1"


def test_scene_entity_lookup(scene):

    entity = scene.get_entity("panda_1")

    assert entity.type == EntityType.ROBOT


def test_scene_entity_id_lookup(scene):

    entity = scene.get_entity("panda_1")

    assert scene.get_entity_by_id(entity.id) is entity


def test_scene_robot_lookup(scene):

    assert scene.get_robot_entity("panda_1").name == "panda_1"


def test_scene_object_lookup(scene):

    assert scene.get_object_entity("cube_1").name == "cube_1"


def test_scene_wrong_type(scene):

    with pytest.raises(EntityTypeError):

        scene.get_robot_entity("cube_1")


def test_scene_unknown_entity(scene):

    with pytest.raises(EntityNotFoundError):

        scene.get_entity("missing")


def test_scene_has_entity(scene):

    assert scene.has_entity("panda_1")

    assert not scene.has_entity("missing")


def test_scene_count_by_type(scene):

    assert scene.count(EntityType.ROBOT) == 2

    assert scene.count(EntityType.OBJECT) == 1


def test_scene_get_entities(scene):

    assert scene.get_entities(EntityType.ROBOT) == scene.robots


def test_scene_entity_names(scene):

    assert "panda_1" in scene.entity_names

    assert "cube_1" in scene.entity_names


def test_invalid_scene_name():

    with pytest.raises(SceneValidationError):

        Scene("")


def test_duplicate_scene_entities():

    with pytest.raises(DuplicateEntityError):

        Scene(
            name="invalid",
            entities=(
                Entity("robot", EntityType.ROBOT),
                Entity("robot", EntityType.ROBOT),
            ),
        )
