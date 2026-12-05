import json
import re

from motion.passive import PRIMITIVES
from reasoning.__main__ import DEMO_COMMAND, HERE, plan_request


def test_demo_loads_the_default_recorded_primitive():
    scene = json.loads((HERE / "demo_scene.json").read_text())
    result = plan_request(scene, DEMO_COMMAND, "offline")
    assert result["status"] == "success"
    assert result["actions"] == [{"action": "reach", "arm": "right", "object_id": "glass_1"}]


def test_browser_preview_offers_captured_primitives():
    html = (HERE / "demo.html").read_text()
    assert all(f'["{action}",' in html for action in PRIMITIVES)
    assert all(code not in html for code in ("pick_up", "move_to", "tilt_wrist", "return_upright"))


def test_bundled_directional_actions_match_offline_plans():
    html = (HERE / "demo.html").read_text()
    scene = json.loads((HERE / "demo_scene.json").read_text())
    presets = re.findall(r'(\w+): \{command: "([^"]+)", actions: (\[\["move_relative"[^\n]+\])\}', html)
    assert {"moveLeft", "moveUp"} <= {key for key, _, _ in presets}
    for key, command, encoded in presets:
        assert f'<option value="{key}">' in html
        bundled = [
            {"action": name, "arm": arm, "object_id": object_id, "offset_m": offset}
            for name, arm, object_id, offset in json.loads(encoded)
        ]
        result = plan_request(scene, command, "offline")
        assert result["actions"] == bundled
