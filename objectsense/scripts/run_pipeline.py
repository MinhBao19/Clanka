#!/usr/bin/env python
"""CLI runner for the objectsense perception pipeline.

Examples
--------
Synthetic, 30 frames, log to run.rrd:
    python scripts/run_pipeline.py --source synthetic --frames 30 --rrd run.rrd
Webcam:
    python scripts/run_pipeline.py --source webcam --index 0
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from objectsense.camera import SyntheticCameraSource, WebcamCameraSource
from objectsense.detector import ArucoDetector
from objectsense.pipeline import PerceptionPipeline
from objectsense.pose import PnPPoseEstimator
from objectsense.rerun_logger import RerunLogger
from objectsense.renderer import SceneObject, SyntheticScene, default_intrinsics


def _table_pose(x: float) -> np.ndarray:
    """Box resting at z=0, lined up along world +X, marker (+Z face) up."""
    T = np.eye(4)
    T[:3, 3] = [x, 0.0, 0.045]
    return T


def _overview_camera(distance: float = 0.5) -> np.ndarray:
    """Camera 0.5 m above the table looking straight down (camera-from-world)."""
    T_wc = np.eye(4)
    T_wc[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    T_wc[:3, 3] = [0.0, 0.0, distance]
    return np.linalg.inv(T_wc)


def _webcam_marker_points(marker_id: int) -> np.ndarray:
    """Fallback 3D corners for an 8 cm printed marker (webcam mode)."""
    h = 0.04
    return np.array(
        [[+h, -h, 0], [-h, -h, 0], [-h, +h, 0], [+h, +h, 0]], dtype=np.float64
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the objectsense perception pipeline.")
    ap.add_argument("--source", choices=["synthetic", "webcam"], default="synthetic")
    ap.add_argument("--frames", type=int, default=None, help="number of frames (default: unlimited)")
    ap.add_argument("--rrd", type=str, default=None, help="path to .rrd log file")
    ap.add_argument("--app-id", type=str, default="objectsense")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--index", type=int, default=0, help="webcam index")
    ap.add_argument("--n-objects", type=int, default=5)
    ap.add_argument("--moving", action="store_true", help="move the synthetic camera")
    args = ap.parse_args()

    intr = default_intrinsics()

    if args.source == "synthetic":
        # Same table-top layout as the test suite: N boxes in a row.
        n = max(1, args.n_objects)
        xs = np.linspace(-0.16, 0.16, n)
        classes = ["can", "cup", "box", "book", "bottle", "mug", "jar",
                  "tin", "pad", "pot"]
        objects = [
            SceneObject(
                marker_id=i,
                object_class=classes[i % len(classes)],
                size=(0.09, 0.09, 0.09),
                world_pose=_table_pose(xs[i]),
            )
            for i in range(n)
        ]
        scene = SyntheticScene(objects=objects, intrinsics=intr, rng_seed=0)
        cam = _overview_camera()
        source = SyntheticCameraSource(scene, camera_pose=cam, n_frames=args.frames)
        detector = ArucoDetector(
            marker_classes={i: classes[i % len(classes)] for i in range(n)}
        )
        estimator = PnPPoseEstimator(marker_points_fn=scene.marker_corners_3d)
    else:
        source = WebcamCameraSource(args.index, intr)
        detector = ArucoDetector()
        estimator = PnPPoseEstimator(marker_points_fn=_webcam_marker_points)
        if args.frames is not None:
            source._n_frames = args.frames  # type: ignore[attr-defined]

    logger = RerunLogger(app_id=args.app_id, rrd_path=args.rrd)

    pipeline = PerceptionPipeline(source, detector, estimator, logger=logger)
    results = pipeline.run(n_frames=args.frames, fps=args.fps)

    n_det = sum(len(r.detections) for r in results)
    print(f"processed {len(results)} frames, {n_det} detections total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
