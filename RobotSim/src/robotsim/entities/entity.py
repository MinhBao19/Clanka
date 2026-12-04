from dataclasses import dataclass, field
from math import isfinite, sqrt
from re import fullmatch
from uuid import uuid4

from robotsim.entities.exceptions import EntityValidationError
from robotsim.entities.types import EntityType


@dataclass(frozen=True, slots=True)
class Entity:
    """Immutable logical entity within a simulation scene.

    Entity names are unique within a scene.

    Position and orientation describe the initial entity transform,
    not its current dynamic physics state.

    Quaternion convention: XYZW.
    """

    name: str
    type: EntityType

    id: str = field(default_factory=lambda: uuid4().hex)

    namespace: str = ""

    position: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )

    orientation: tuple[float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        1.0,
    )

    body_names: tuple[str, ...] = ()
    joint_names: tuple[str, ...] = ()
    actuator_names: tuple[str, ...] = ()

    root_body_name: str | None = None

    def __post_init__(self) -> None:

        if not isinstance(self.name, str):
            raise EntityValidationError(
                "Entity name must be a string"
            )

        if not fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", self.name):
            raise EntityValidationError(
                f"Invalid entity name: {self.name!r}"
            )

        if not isinstance(self.type, EntityType):
            raise EntityValidationError(
                f"Invalid entity type: {self.type!r}"
            )

        if not isinstance(self.id, str) or not self.id.strip():
            raise EntityValidationError(
                "Entity ID must be a non-empty string"
            )

        if not isinstance(self.namespace, str):
            raise EntityValidationError(
                "Entity namespace must be a string"
            )

        if self.namespace:
            if not fullmatch(
                r"[A-Za-z_][A-Za-z0-9_-]*/",
                self.namespace,
            ):
                raise EntityValidationError(
                    f"Invalid namespace: {self.namespace!r}"
                )

        position = self._validate_vector(
            self.position,
            expected_size=3,
            label="Position",
        )

        orientation = self._validate_vector(
            self.orientation,
            expected_size=4,
            label="Orientation",
        )

        norm = sqrt(sum(value * value for value in orientation))

        if not isfinite(norm) or norm < 1.0e-12:
            raise EntityValidationError(
                "Orientation must have a finite non-zero norm"
            )

        orientation = tuple(
            value / norm
            for value in orientation
        )

        object.__setattr__(self, "position", position)
        object.__setattr__(self, "orientation", orientation)

        for attribute in (
            "body_names",
            "joint_names",
            "actuator_names",
        ):

            values = getattr(self, attribute)

            if isinstance(values, str):
                raise EntityValidationError(
                    f"{attribute} must be a collection of names"
                )

            try:
                values = tuple(values)
            except TypeError as exc:
                raise EntityValidationError(
                    f"{attribute} must be iterable"
                ) from exc

            if any(
                not isinstance(name, str) or not name
                for name in values
            ):
                raise EntityValidationError(
                    f"Invalid name in {attribute}"
                )

            if len(values) != len(set(values)):
                raise EntityValidationError(
                    f"Duplicate names in {attribute}"
                )

            object.__setattr__(self, attribute, values)

        if self.root_body_name is not None:
            if self.root_body_name not in self.body_names:
                raise EntityValidationError(
                    "Root body must belong to the entity"
                )

    @staticmethod
    def _validate_vector(
        values,
        expected_size: int,
        label: str,
    ) -> tuple[float, ...]:

        try:
            result = tuple(float(value) for value in values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EntityValidationError(
                f"{label} must contain numeric values"
            ) from exc

        if len(result) != expected_size:
            raise EntityValidationError(
                f"{label} must contain {expected_size} values"
            )

        if not all(isfinite(value) for value in result):
            raise EntityValidationError(
                f"{label} must contain finite values"
            )

        return result

    def qualify_name(self, local_name: str) -> str:
        """Convert an entity-local name to a physics-global name."""

        if not isinstance(local_name, str) or not local_name:
            raise EntityValidationError(
                "Local name must be a non-empty string"
            )

        if "/" in local_name:
            raise EntityValidationError(
                "Expected a local name, not a qualified name"
            )

        return f"{self.namespace}{local_name}"

    def local_name(self, global_name: str) -> str:
        """Convert a physics-global name to an entity-local name."""

        if not isinstance(global_name, str) or not global_name:
            raise EntityValidationError(
                "Global name must be a non-empty string"
            )

        if not global_name.startswith(self.namespace):
            raise EntityValidationError(
                f"Name '{global_name}' does not belong to "
                f"namespace '{self.namespace}'"
            )

        result = global_name[len(self.namespace):]

        if not result or "/" in result:
            raise EntityValidationError(
                f"Invalid local name derived from '{global_name}'"
            )

        return result
