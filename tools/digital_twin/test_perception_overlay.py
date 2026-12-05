from unittest.mock import Mock

import numpy as np
import rerun as rr

from tools.digital_twin.perception_overlay import PerceptionOverlay


def observation(timestamp, frame, positions):
    return {
        "source": "live", "simulated": False, "coordinate_frame": frame,
        "timestamp": timestamp, "objects": [
            {"id": object_id, "label": "soda_can", "position_valid": True,
             "center_position_m": position, "dimensions": {"height_m": .137, "diameter_m": .053}}
            for object_id, position in positions.items()
        ],
    }


def test_tracks_move_independently_and_expire_without_robot_updates():
    log = Mock()
    overlay = PerceptionOverlay(alpha=.5)
    first = observation(100, "baxter_base", {"soda_can_1": [.4, 0, .5], "soda_can_2": [.6, 0, .5]})
    second = observation(100.2, "baxter_base", {"soda_can_1": [.6, 0, .5]})
    overlay.update(log, (first, None), now=100, clock=20)
    overlay.update(log, (second, None), now=100.2, clock=20.2)
    np.testing.assert_allclose(overlay.tracks["world/perception/soda_can_1"][0], [.5, 0, .5])
    assert "world/perception/soda_can_2" in overlay.tracks

    overlay.update(log, (second, None), now=101.05, clock=21.05)
    assert set(overlay.tracks) == {"world/perception/soda_can_1"}
    overlay.update(log, (None, "disconnected"), now=101.1, clock=21.1)
    assert not overlay.tracks
    clears = {call.args[0] for call in log.call_args_list if isinstance(call.args[1], rr.Clear)}
    assert clears == {"world/perception/soda_can_1", "world/perception/soda_can_2"}


def test_camera_transform_only_applies_to_camera_frame():
    transform = np.eye(4)
    transform[:3, 3] = [.2, -.1, .4]
    overlay = PerceptionOverlay(transform=transform)
    log = Mock()
    for frame, expected in [("camera_optical", [.3, .1, 1.0]), ("baxter_base", [.1, .2, .6])]:
        scene = observation(100, frame, {"soda_can_1": [.1, .2, .6]})
        overlay.update(log, (scene, None), now=100, clock=20)
        np.testing.assert_allclose(overlay.tracks["world/perception/soda_can_1"][0], expected)
        overlay = PerceptionOverlay(transform=transform)
    scene["simulated"] = True
    overlay.update(log, (scene, None), now=100, clock=20)
    assert not overlay.tracks
