from dataclasses import replace

from robotsim.entities import Entity, EntityType
from robotsim.physics import ModelMetadata


def scope_robot_metadata(
    metadata: ModelMetadata,
    entity: Entity,
) -> ModelMetadata:
    """Construct entity-local metadata.

    Names become entity-local, while numerical IDs and state
    addresses remain global to the compiled physics model.
    """

    if entity.type != EntityType.ROBOT:
        raise ValueError(
            f"Entity '{entity.name}' is not a robot"
        )

    def local(name: str | None) -> str | None:

        if name is None:
            return None

        return entity.local_name(name)

    joints = tuple(
        replace(
            metadata.get_joint(name),
            name=local(name),
            body_name=local(
                metadata.get_joint(name).body_name
            ),
        )
        for name in entity.joint_names
    )

    actuators = tuple(
        replace(
            metadata.get_actuator(name),
            name=local(name),
            joint_name=local(
                metadata.get_actuator(name).joint_name
            ),
            target_name=local(
                metadata.get_actuator(name).target_name
            ),
        )
        for name in entity.actuator_names
    )

    body_names = set(entity.body_names)

    bodies = []

    for name in entity.body_names:

        body = metadata.get_body(name)

        parent_is_local = (
            body.parent_name in body_names
        )

        bodies.append(
            replace(
                body,
                name=local(name),
                parent_id=(
                    body.parent_id
                    if parent_is_local
                    else None
                ),
                parent_name=(
                    local(body.parent_name)
                    if parent_is_local
                    else None
                ),
            )
        )

    return ModelMetadata(
        name=entity.name,
        joints=joints,
        actuators=actuators,
        bodies=tuple(bodies),

        # Keyframes contain global state vectors.
        # Do not expose them as entity-local keyframes.
        keyframes=(),
    )
