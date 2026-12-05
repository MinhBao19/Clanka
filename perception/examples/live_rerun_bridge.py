import argparse
import time

import numpy as np
import requests
import rerun as rr


UPDATE_INTERVAL = 0.2
SMOOTHING_ALPHA = 0.55
OBJECT_TIMEOUT = 1.0

COLORS = {
    "soda_can": [70, 130, 240],
    "can": [70, 130, 240],
    "cup": [240, 240, 240],
}

DIMENSIONS = {
    "soda_can": [0.053, 0.053, 0.137],
    "can": [0.053, 0.053, 0.137],
    "cup": [0.080, 0.080, 0.081],
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8003/scene"
    )

    parser.add_argument(
        "--transform",
        default=None,
        help="Camera-to-Baxter 4x4 matrix in a text file"
    )

    parser.add_argument(
        "--connect",
        default=None,
        help="Existing Rerun gRPC server URL"
    )

    return parser.parse_args()


def load_transform(path):
    if path is None:
        return None

    matrix = np.loadtxt(path)

    if matrix.shape != (4, 4):
        raise ValueError("Expected a 4x4 transform")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Invalid transform values")

    if not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous transform")

    rotation = matrix[:3, :3]

    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1e-3
    ):
        raise ValueError("Invalid rotation matrix")

    if not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-3
    ):
        raise ValueError("Invalid rotation determinant")

    return matrix


def get_position(obj):
    position = obj.get("center_position_m")

    if position is None:
        return None

    if isinstance(position, dict):
        position = [
            position["x"],
            position["y"],
            position["z"],
        ]

    position = np.asarray(position, dtype=float)

    if position.shape != (3,):
        return None

    if not np.all(np.isfinite(position)):
        return None

    return position


def convert_position(position, frame, transform):
    if frame in ("baxter_base", "base"):
        return position, "world/perception"

    if frame != "camera_optical":
        return None, None

    if transform is not None:
        homogeneous = np.append(position, 1.0)
        converted = transform @ homogeneous

        return converted[:3], "world/perception"

    # Camera-relative preview only:
    # optical: X right, Y down, Z forward
    # preview: X forward, Y left, Z up
    x, y, z = position

    return np.array([z, -x, -y]), "world/camera_preview"


def main():
    args = parse_args()
    transform = load_transform(args.transform)

    rr.init("Clanka Live Perception")

    if args.connect:
        rr.connect_grpc(args.connect)
    else:
        rr.spawn()

    rr.log(
        "world",
        rr.ViewCoordinates.RIGHT_HAND_Z_UP,
        static=True,
    )

    tracked = {}
    session = requests.Session()

    print("Live perception bridge started")
    print(f"API: {args.url}")
    print("Visualisation only. No robot commands.")

    if transform is None:
        print(
            "No camera-to-Baxter transform supplied. "
            "Camera-relative data will be labelled PREVIEW."
        )

    def remove_object(object_id):
        item = tracked.pop(object_id, None)

        if item is not None:
            rr.log(
                item["path"],
                rr.Clear(recursive=True),
            )

    try:
        while True:
            try:
                response = session.get(
                    args.url,
                    timeout=2
                )

                response.raise_for_status()
                scene = response.json()

                if scene.get("simulated", False):
                    raise ValueError(
                        "Mock data received. Start live API."
                    )

                now = time.monotonic()
                current_ids = set()

                for obj in scene.get("objects", []):
                    if not obj.get("visible", True):
                        continue

                    if not obj.get(
                        "position_valid",
                        scene.get("position_valid", False)
                    ):
                        continue

                    object_id = obj.get("id")
                    label = obj.get("label")

                    if not object_id:
                        continue

                    if label not in DIMENSIONS:
                        continue

                    position = get_position(obj)

                    if position is None:
                        continue

                    frame = obj.get(
                        "coordinate_frame",
                        scene.get("coordinate_frame")
                    )

                    position, root = convert_position(
                        position,
                        frame,
                        transform
                    )

                    if position is None:
                        continue

                    path = f"{root}/{object_id}"

                    old = tracked.get(object_id)

                    if old is not None:
                        if old["path"] != path:
                            remove_object(object_id)
                        else:
                            position = (
                                SMOOTHING_ALPHA * position
                                + (1 - SMOOTHING_ALPHA)
                                * old["position"]
                            )

                    tracked[object_id] = {
                        "position": position,
                        "last_seen": now,
                        "path": path,
                    }

                    current_ids.add(object_id)

                    size = np.asarray(
                        DIMENSIONS[label]
                    )

                    display_label = object_id

                    if root.endswith("camera_preview"):
                        display_label += " (PREVIEW)"

                    rr.log(
                        path,
                        rr.Boxes3D(
                            centers=[position.tolist()],
                            half_sizes=[(size / 2).tolist()],
                            colors=[COLORS[label]],
                            labels=[display_label],
                        ),
                    )

                for object_id in list(tracked):
                    if object_id in current_ids:
                        continue

                    age = (
                        now
                        - tracked[object_id]["last_seen"]
                    )

                    if age > OBJECT_TIMEOUT:
                        remove_object(object_id)

                print(
                    f"\rLive objects: {len(current_ids)} | "
                    f"Displayed: {len(tracked)}     ",
                    end="",
                    flush=True,
                )

            except (
                requests.RequestException,
                ValueError,
                KeyError,
                TypeError
            ) as error:

                for object_id in list(tracked):
                    remove_object(object_id)

                print(f"\nScene unavailable: {error}")

            time.sleep(UPDATE_INTERVAL)

    except KeyboardInterrupt:
        print("\nBridge stopped.")

    finally:
        for object_id in list(tracked):
            remove_object(object_id)

        session.close()


if __name__ == "__main__":
    main()