from threading import RLock

from robotsim.entities.entity import Entity
from robotsim.entities.exceptions import (
    DuplicateEntityError,
    EntityNotFoundError,
    EntityTypeError,
    EntityValidationError,
)
from robotsim.entities.types import EntityType


class EntityRegistry:
    """Thread-safe registry of logical simulation entities."""

    def __init__(self) -> None:

        self._lock = RLock()

        self._entities_by_id: dict[str, Entity] = {}

        self._ids_by_name: dict[str, str] = {}

        self._ids_by_namespace: dict[str, str] = {}

    def __len__(self) -> int:

        with self._lock:
            return len(self._entities_by_id)

    def __contains__(self, name: str) -> bool:

        with self._lock:
            return name in self._ids_by_name

    def register(self, entity: Entity) -> Entity:

        if not isinstance(entity, Entity):
            raise EntityValidationError(
                "Only Entity instances can be registered"
            )

        with self._lock:

            if entity.id in self._entities_by_id:
                raise DuplicateEntityError(
                    f"Entity ID already exists: {entity.id}"
                )

            if entity.name in self._ids_by_name:
                raise DuplicateEntityError(
                    f"Entity name already exists: {entity.name}"
                )

            if (
                entity.namespace
                and entity.namespace in self._ids_by_namespace
            ):
                raise DuplicateEntityError(
                    f"Entity namespace already exists: "
                    f"{entity.namespace}"
                )

            self._entities_by_id[entity.id] = entity

            self._ids_by_name[entity.name] = entity.id

            if entity.namespace:
                self._ids_by_namespace[entity.namespace] = entity.id

            return entity

    def get(
        self,
        name: str,
        expected_type: EntityType | None = None,
    ) -> Entity:

        with self._lock:

            entity_id = self._ids_by_name.get(name)

            if entity_id is None:
                raise EntityNotFoundError(
                    f"Unknown entity: {name}"
                )

            entity = self._entities_by_id[entity_id]

            self._validate_type(entity, expected_type)

            return entity

    def get_by_id(
        self,
        entity_id: str,
        expected_type: EntityType | None = None,
    ) -> Entity:

        with self._lock:

            entity = self._entities_by_id.get(entity_id)

            if entity is None:
                raise EntityNotFoundError(
                    f"Unknown entity ID: {entity_id}"
                )

            self._validate_type(entity, expected_type)

            return entity

    def get_by_namespace(self, namespace: str) -> Entity:

        with self._lock:

            entity_id = self._ids_by_namespace.get(namespace)

            if entity_id is None:
                raise EntityNotFoundError(
                    f"Unknown entity namespace: {namespace}"
                )

            return self._entities_by_id[entity_id]

    def remove(self, name: str) -> Entity:

        with self._lock:

            entity = self.get(name)

            del self._entities_by_id[entity.id]

            del self._ids_by_name[entity.name]

            if entity.namespace:
                del self._ids_by_namespace[entity.namespace]

            return entity

    def list(
        self,
        entity_type: EntityType | None = None,
    ) -> tuple[Entity, ...]:

        with self._lock:

            if entity_type is None:
                return tuple(self._entities_by_id.values())

            return tuple(
                entity
                for entity in self._entities_by_id.values()
                if entity.type == entity_type
            )

    @property
    def names(self) -> tuple[str, ...]:

        with self._lock:
            return tuple(self._ids_by_name)

    @property
    def ids(self) -> tuple[str, ...]:

        with self._lock:
            return tuple(self._entities_by_id)

    def count(
        self,
        entity_type: EntityType | None = None,
    ) -> int:

        return len(self.list(entity_type))

    def clear(self) -> None:

        with self._lock:

            self._entities_by_id.clear()

            self._ids_by_name.clear()

            self._ids_by_namespace.clear()

    @staticmethod
    def _validate_type(
        entity: Entity,
        expected_type: EntityType | None,
    ) -> None:

        if expected_type is None:
            return

        if entity.type != expected_type:
            raise EntityTypeError(
                f"Entity '{entity.name}' has type "
                f"'{entity.type.value}', expected "
                f"'{expected_type.value}'"
            )
