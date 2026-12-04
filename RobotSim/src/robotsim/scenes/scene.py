from robotsim.entities import (
    Entity,
    EntityRegistry,
    EntityType,
)

from robotsim.scenes.exceptions import SceneValidationError


class Scene:
    """Backend-independent logical simulation scene."""

    def __init__(
        self,
        name: str,
        entities: tuple[Entity, ...] = (),
    ) -> None:

        if not isinstance(name, str) or not name.strip():
            raise SceneValidationError(
                "Scene name must be a non-empty string"
            )

        self._name = name

        self._registry = EntityRegistry()

        for entity in entities:
            self._registry.register(entity)

    @property
    def name(self) -> str:

        return self._name

    @property
    def entities(self) -> tuple[Entity, ...]:

        return self._registry.list()

    @property
    def entity_names(self) -> tuple[str, ...]:

        return self._registry.names

    @property
    def entity_count(self) -> int:

        return len(self._registry)

    @property
    def robots(self) -> tuple[Entity, ...]:

        return self._registry.list(EntityType.ROBOT)

    @property
    def objects(self) -> tuple[Entity, ...]:

        return self._registry.list(EntityType.OBJECT)

    @property
    def environments(self) -> tuple[Entity, ...]:

        return self._registry.list(EntityType.ENVIRONMENT)

    @property
    def sensors(self) -> tuple[Entity, ...]:

        return self._registry.list(EntityType.SENSOR)

    @property
    def cameras(self) -> tuple[Entity, ...]:

        return self._registry.list(EntityType.CAMERA)

    @property
    def lights(self) -> tuple[Entity, ...]:

        return self._registry.list(EntityType.LIGHT)

    @property
    def frames(self) -> tuple[Entity, ...]:

        return self._registry.list(EntityType.FRAME)

    def get_entity(self, name: str) -> Entity:

        return self._registry.get(name)

    def get_entity_by_id(self, entity_id: str) -> Entity:

        return self._registry.get_by_id(entity_id)

    def get_robot_entity(self, name: str) -> Entity:

        return self._registry.get(
            name,
            expected_type=EntityType.ROBOT,
        )

    def get_object_entity(self, name: str) -> Entity:

        return self._registry.get(
            name,
            expected_type=EntityType.OBJECT,
        )

    def get_entities(
        self,
        entity_type: EntityType,
    ) -> tuple[Entity, ...]:

        return self._registry.list(entity_type)

    def has_entity(self, name: str) -> bool:

        return name in self._registry

    def count(
        self,
        entity_type: EntityType | None = None,
    ) -> int:

        return self._registry.count(entity_type)
