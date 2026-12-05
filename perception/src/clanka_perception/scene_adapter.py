LABEL_MAP = {
    "soda_can": "can",
    "cup": "cup",
}

def make_transform(position):
    x, y, z = map(float, position)

    return [
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, y],
        [0.0, 0.0, 1.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ]

def to_reasoning_scene(scene):
    objects = []

    frame = scene.get("coordinate_frame")

    for obj in scene.get("objects", []):

        if not obj.get("visible", True):
            continue

        if not obj.get("position_valid", False):
            continue

        if frame != "baxter_base":
            continue

        position = obj.get("center_position_m")

        if position is None or not obj.get("id"):
            continue

        dimensions = obj.get("dimensions") or {}

        height = dimensions.get("height_m")
        diameter = dimensions.get("diameter_m")

        size = None

        if height is not None and diameter is not None:
            size = [diameter, diameter, height]

        objects.append({
            "object_id": obj["id"],
            "tag": LABEL_MAP.get(
                obj["label"], obj["label"]
            ),
            "transform": make_transform(position),
            "size_m": size,
            "size_source": "configured_dimensions",
        })

    return {
        "frame_id": "base",
        "objects": objects,
    }