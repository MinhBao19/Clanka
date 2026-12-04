from uuid import uuid4

import numpy as np
import pytest

from robotsim.communication import (
    FRAME_HEADER,
    ProtocolError,
    encode_rendering_frame,
    decode_rendering_frame,
)

from robotsim.rendering import (
    create_rendering_snapshot,
)


@pytest.fixture
def snapshot():

    return create_rendering_snapshot(

        scene_revision=uuid4().hex,

        simulation_time=2.0,

        step_count=1000,

        status="running",

        body_positions=np.array([

            [0.0, 0.0, 0.0],

            [1.0, 2.0, 3.0],
        ]),

        body_orientations=np.array([

            [0.0, 0.0, 0.0, 1.0],

            [0.0, 0.0, 1.0, 0.0],
        ]),
    )


def test_header_size():

    assert FRAME_HEADER.size == 44


def test_encoded_size(snapshot):

    payload = encode_rendering_frame(snapshot)

    assert len(payload) == 44 + 2 * 28


def test_roundtrip_revision(snapshot):

    frame = decode_rendering_frame(
        encode_rendering_frame(snapshot)
    )

    assert frame.scene_revision == (
        snapshot.scene_revision
    )


def test_roundtrip_time(snapshot):

    frame = decode_rendering_frame(
        encode_rendering_frame(snapshot)
    )

    assert frame.simulation_time == 2.0


def test_roundtrip_step_count(snapshot):

    frame = decode_rendering_frame(
        encode_rendering_frame(snapshot)
    )

    assert frame.step_count == 1000


def test_roundtrip_transforms(snapshot):

    frame = decode_rendering_frame(
        encode_rendering_frame(snapshot)
    )

    np.testing.assert_array_equal(

        frame.transforms,

        snapshot.packed_transforms().to_numpy(),
    )


def test_body_count(snapshot):

    frame = decode_rendering_frame(
        encode_rendering_frame(snapshot)
    )

    assert frame.body_count == 2


def test_readonly_transforms(snapshot):

    frame = decode_rendering_frame(
        encode_rendering_frame(snapshot)
    )

    assert not frame.transforms.flags.writeable


def test_invalid_magic(snapshot):

    payload = encode_rendering_frame(snapshot)

    payload = b"TEST" + payload[4:]

    with pytest.raises(ProtocolError):

        decode_rendering_frame(payload)


def test_invalid_version(snapshot):

    payload = bytearray(
        encode_rendering_frame(snapshot)
    )

    payload[4:6] = (999).to_bytes(
        2,
        "little",
    )

    with pytest.raises(ProtocolError):

        decode_rendering_frame(bytes(payload))


def test_invalid_message_type(snapshot):

    payload = bytearray(
        encode_rendering_frame(snapshot)
    )

    payload[6:8] = (999).to_bytes(
        2,
        "little",
    )

    with pytest.raises(ProtocolError):

        decode_rendering_frame(bytes(payload))


def test_incomplete_header():

    with pytest.raises(ProtocolError):

        decode_rendering_frame(b"RSIM")


def test_incomplete_payload(snapshot):

    payload = encode_rendering_frame(snapshot)

    with pytest.raises(ProtocolError):

        decode_rendering_frame(payload[:-1])


def test_extra_payload(snapshot):

    payload = encode_rendering_frame(snapshot)

    with pytest.raises(ProtocolError):

        decode_rendering_frame(payload + b"\x00")
