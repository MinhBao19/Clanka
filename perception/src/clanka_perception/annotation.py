"""Draw the object annotations used by the Clanka perception monitor."""

import cv2


COLORS = {
    "soda_can": (255, 180, 0),
    "cup": (0, 255, 0)
}


def draw_observation(image, observation):

    display = image.copy()

    for obj in observation["objects"]:

        x1, y1, x2, y2 = map(
            int, obj["bbox_xyxy"]
        )

        cx, cy = map(
            int, obj["center_px"]
        )

        color = COLORS.get(
            obj["label"],
            (0, 255, 255)
        )

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.circle(
            display,
            (cx, cy),
            4,
            color,
            -1
        )

        label = (
            f"{obj.get('id') or obj['label']} "
            f"{obj['confidence']:.2f}"
        )

        cv2.putText(
            display,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        if obj["depth_valid"]:

            distance = obj["distance_m"]

            x, y, z = obj["camera_position_m"]

            details = [
                f"Distance: {distance:.3f} m",
                f"X: {x:.3f} m",
                f"Y: {y:.3f} m",
                f"Z: {z:.3f} m"
            ]

        else:
            details = [
                "Physical depth unavailable"
            ]

        for i, text in enumerate(details):

            cv2.putText(
                display,
                text,
                (x1, y2 + 20 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )

    return display
