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
import itertools
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from objectsense.camera import SyntheticCameraSource, WebcamCameraSource
from objectsense.detector import ArucoDetector
from objectsense.pipeline import PerceptionPipeline
from objectsense.pose import PnPPoseEstimator
from objectsense.rerun_logger import RerunLogger
from objectsense.renderer import SceneObject, SyntheticScene, default_intrinsics


def _table_pose(x: float, height: float) -> np.ndarray:
    """Box resting at z=0, lined up along world +X, marker (+Z face) up."""
    T = np.eye(4)
    T[:3, 3] = [x, 0.0, height / 2.0]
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
    ap.add_argument("--jsonl", type=Path, help="write one scene snapshot per frame to this file")
    ap.add_argument("--app-id", type=str, default="objectsense")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--index", type=int, default=0, help="webcam index")
    ap.add_argument(
        "--object-sizes", type=Path, help="webcam calibration JSON mapping marker IDs to [x, y, z] metres"
    )
    ap.add_argument("--n-objects", type=int, default=5)
    ap.add_argument("--moving", action="store_true", help="move the synthetic camera")
    args = ap.parse_args()

    intr = default_intrinsics()

    if args.source == "synthetic":
        # Same table-top layout as the test suite: N boxes in a row.
        n = max(1, args.n_objects)
        xs = np.linspace(-0.16, 0.16, n)
        models = [
            ("can", (0.060, 0.060, 0.120)),
            ("cup", (0.075, 0.075, 0.095)),
            ("box", (0.070, 0.090, 0.070)),
            ("book", (0.070, 0.105, 0.025)),
            ("bottle", (0.052, 0.052, 0.165)),
            ("mug", (0.075, 0.070, 0.090)),
            ("jar", (0.065, 0.065, 0.115)),
            ("tin", (0.060, 0.085, 0.040)),
            ("pad", (0.065, 0.085, 0.015)),
            ("pot", (0.080, 0.080, 0.085)),
        ]
        objects = [
            SceneObject(marker_id=i, object_class=tag, size=size, world_pose=_table_pose(x, size[2]))
            for i, (x, (tag, size)) in enumerate(zip(xs, itertools.cycle(models)))
        ]
        scene = SyntheticScene(objects=objects, intrinsics=intr, rng_seed=0)
        cam = _overview_camera()
        source = SyntheticCameraSource(scene, camera_pose=cam, n_frames=args.frames)
        detector = ArucoDetector(
            marker_classes={obj.marker_id: obj.object_class for obj in objects}
        )
        estimator = PnPPoseEstimator(marker_points_fn=scene.marker_corners_3d)
    else:
        source = WebcamCameraSource(args.index, intr)
        marker_sizes_m = None
        try:
            if args.object_sizes is not None:
                calibration = json.loads(args.object_sizes.read_text(encoding="utf-8"))
                if not isinstance(calibration, dict):
                    raise ValueError("expected a JSON object keyed by marker ID")
                marker_sizes_m = {int(marker_id): size for marker_id, size in calibration.items()}
            detector = ArucoDetector(marker_sizes_m=marker_sizes_m)
        except (OSError, ValueError, TypeError) as exc:
            ap.error(f"--object-sizes: {exc}")
        estimator = PnPPoseEstimator(marker_points_fn=_webcam_marker_points)
        if args.frames is not None:
            source._n_frames = args.frames  # type: ignore[attr-defined]

    logger = RerunLogger(app_id=args.app_id, rrd_path=args.rrd)

    pipeline = PerceptionPipeline(source, detector, estimator, logger=logger)
    output = args.jsonl.open("w", encoding="utf-8") if args.jsonl else nullcontext()
    with output as stream:
        def write_snapshot(result):
            print(json.dumps(result.scene_snapshot(), allow_nan=False), file=stream, flush=True)

        results = pipeline.run(
            n_frames=args.frames, fps=args.fps, on_result=write_snapshot if stream is not None else None
        )

    n_det = sum(len(r.detections) for r in results)
    print(f"processed {len(results)} frames, {n_det} detections total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
