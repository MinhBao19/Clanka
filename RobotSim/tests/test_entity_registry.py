from concurrent.futures import ThreadPoolExecutor

import pytest

from robotsim.entities import (
    Entity,
    EntityType,
    EntityRegistry,
    DuplicateEntityError,
    EntityNotFoundError,
    EntityTypeError,
    EntityValidationError,
)


@pytest.fixture
def registry():

    return EntityRegistry()


@pytest.fixture
def robot():

    return Entity(
        name="panda_1",
        type=EntityType.ROBOT,
        namespace="panda_1/",
    )


@pytest.fixture
def cube():

    return Entity(
        name="cube_1",
        type=EntityType.OBJECT,
        namespace="cube_1/",
    )


def test_empty_registry(registry):

    assert len(registry) == 0

    assert registry.names == ()

    assert registry.ids == ()


def test_register_entity(registry, robot):

    assert registry.register(robot) is robot

    assert len(registry) == 1


def test_lookup_by_name(registry, robot):

    registry.register(robot)

    assert registry.get("panda_1") is robot


def test_lookup_by_id(registry, robot):

    registry.register(robot)

    assert registry.get_by_id(robot.id) is robot


def test_lookup_by_namespace(registry, robot):

    registry.register(robot)

    assert registry.get_by_namespace("panda_1/") is robot


def test_contains(registry, robot):

    registry.register(robot)

    assert "panda_1" in registry

    assert "missing" not in registry


def test_duplicate_name(registry, robot):

    registry.register(robot)

    duplicate = Entity(
        name=robot.name,
        type=EntityType.ROBOT,
    )

    with pytest.raises(DuplicateEntityError):

        registry.register(duplicate)

    assert len(registry) == 1


def test_duplicate_id(registry, robot):

    registry.register(robot)

    duplicate = Entity(
        name="another_robot",
        type=EntityType.ROBOT,
        id=robot.id,
    )

    with pytest.raises(DuplicateEntityError):

        registry.register(duplicate)


def test_duplicate_namespace(registry, robot):

    registry.register(robot)

    duplicate = Entity(
        name="another_robot",
        type=EntityType.ROBOT,
        namespace=robot.namespace,
    )

    with pytest.raises(DuplicateEntityError):

        registry.register(duplicate)


def test_unknown_name(registry):

    with pytest.raises(EntityNotFoundError):

        registry.get("missing")


def test_unknown_id(registry):

    with pytest.raises(EntityNotFoundError):

        registry.get_by_id("missing")


def test_unknown_namespace(registry):

    with pytest.raises(EntityNotFoundError):

        registry.get_by_namespace("missing/")


def test_expected_type(registry, robot):

    registry.register(robot)

    assert registry.get(
        robot.name,
        EntityType.ROBOT,
    ) is robot


def test_wrong_type(registry, robot):

    registry.register(robot)

    with pytest.raises(EntityTypeError):

        registry.get(robot.name, EntityType.OBJECT)


def test_list_all(registry, robot, cube):

    registry.register(robot)

    registry.register(cube)

    assert registry.list() == (robot, cube)


def test_list_by_type(registry, robot, cube):

    registry.register(robot)

    registry.register(cube)

    assert registry.list(EntityType.ROBOT) == (robot,)

    assert registry.list(EntityType.OBJECT) == (cube,)


def test_count_by_type(registry, robot, cube):

    registry.register(robot)

    registry.register(cube)

    assert registry.count() == 2

    assert registry.count(EntityType.ROBOT) == 1

    assert registry.count(EntityType.OBJECT) == 1

    assert registry.count(EntityType.CAMERA) == 0


def test_remove_entity(registry, robot):

    registry.register(robot)

    removed = registry.remove(robot.name)

    assert removed is robot

    assert len(registry) == 0

    assert robot.name not in registry

    with pytest.raises(EntityNotFoundError):

        registry.get_by_id(robot.id)

    with pytest.raises(EntityNotFoundError):

        registry.get_by_namespace(robot.namespace)


def test_remove_unknown_entity(registry):

    with pytest.raises(EntityNotFoundError):

        registry.remove("missing")


def test_register_after_removal(registry, robot):

    registry.register(robot)

    registry.remove(robot.name)

    registry.register(robot)

    assert registry.get(robot.name) is robot


def test_clear_registry(registry, robot, cube):

    registry.register(robot)

    registry.register(cube)

    registry.clear()

    assert len(registry) == 0

    assert registry.names == ()

    assert registry.ids == ()

    with pytest.raises(EntityNotFoundError):

        registry.get_by_namespace(robot.namespace)


def test_snapshot_isolation(registry, robot, cube):

    registry.register(robot)

    snapshot = registry.list()

    registry.register(cube)

    assert snapshot == (robot,)

    assert len(registry.list()) == 2


def test_invalid_registration(registry):

    with pytest.raises(EntityValidationError):

        registry.register("not_an_entity")


def test_concurrent_registration(registry):

    def register(index):

        return registry.register(
            Entity(
                name=f"robot_{index}",
                type=EntityType.ROBOT,
                namespace=f"robot_{index}/",
            )
        )

    with ThreadPoolExecutor(max_workers=8) as executor:

        entities = tuple(executor.map(register, range(100)))

    assert len(registry) == 100

    assert len({entity.id for entity in entities}) == 100


def test_concurrent_duplicate_registration(registry):

    def register(_):

        try:

            registry.register(
                Entity(
                    name="shared_robot",
                    type=EntityType.ROBOT,
                )
            )

            return True

        except DuplicateEntityError:

            return False

    with ThreadPoolExecutor(max_workers=8) as executor:

        results = tuple(executor.map(register, range(100)))

    assert sum(results) == 1

    assert len(registry) == 1

