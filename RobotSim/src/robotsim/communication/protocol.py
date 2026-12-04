from dataclasses import dataclass
from enum import IntEnum
from math import isfinite
from struct import Struct
from uuid import UUID

import numpy as np

from robotsim.rendering import RenderingSnapshot


PROTOCOL_MAGIC = b"RSIM"
PROTOCOL_VERSION = 1

FRAME_HEADER = Struct("<4sHH16sQdI")

TRANSFORM_WIDTH = 7
TRANSFORM_BYTES = TRANSFORM_WIDTH * 4


class ProtocolError(ValueError):
    pass


class MessageType(IntEnum):

    RENDERING_SNAPSHOT = 1


@dataclass(frozen=True, slots=True)
class RenderingFrame:

    scene_revision: str

    step_count: int
    simulation_time: float

    transforms: np.ndarray

    @property
    def body_count(self) -> int:
        return self.transforms.shape[0]


def encode_rendering_frame(
    snapshot: RenderingSnapshot,
) -> bytes:

    try:

        revision = UUID(
            snapshot.scene_revision
        ).bytes

    except (ValueError, TypeError) as exc:

        raise ProtocolError(
            "Invalid scene revision"
        ) from exc

    transforms = snapshot.packed_transforms()

    header = FRAME_HEADER.pack(

        PROTOCOL_MAGIC,

        PROTOCOL_VERSION,

        MessageType.RENDERING_SNAPSHOT,

        revision,

        snapshot.step_count,

        snapshot.simulation_time,

        snapshot.body_count,
    )

    return header + transforms.data


def decode_rendering_frame(
    payload: bytes,
) -> RenderingFrame:

    if len(payload) < FRAME_HEADER.size:

        raise ProtocolError(
            "Incomplete frame header"
        )

    (
        magic,
        version,
        message_type,
        revision,
        step_count,
        simulation_time,
        body_count,
    ) = FRAME_HEADER.unpack_from(payload)

    if magic != PROTOCOL_MAGIC:

        raise ProtocolError(
            "Invalid protocol identifier"
        )

    if version != PROTOCOL_VERSION:

        raise ProtocolError(
            f"Unsupported protocol version: {version}"
        )

    if message_type != MessageType.RENDERING_SNAPSHOT:

        raise ProtocolError(
            f"Unsupported message type: {message_type}"
        )

    if (
        not isfinite(simulation_time)
        or simulation_time < 0.0
    ):

        raise ProtocolError(
            "Invalid simulation time"
        )

    expected_size = (
        FRAME_HEADER.size
        + body_count * TRANSFORM_BYTES
    )

    if len(payload) != expected_size:

        raise ProtocolError(
            f"Invalid frame size: expected "
            f"{expected_size}, received {len(payload)}"
        )

    transforms = np.frombuffer(

        payload,

        dtype="<f4",

        offset=FRAME_HEADER.size,

    ).reshape(body_count, TRANSFORM_WIDTH)

    if not np.all(np.isfinite(transforms)):

        raise ProtocolError(
            "Non-finite body transformations"
        )

    return RenderingFrame(

        scene_revision=UUID(bytes=revision).hex,

        step_count=step_count,

        simulation_time=simulation_time,

        transforms=transforms,
    )
