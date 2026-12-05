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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from objectsense.camera import SyntheticCameraSource, WebcamCameraSource
from objectsense.detector import ArucoDetector
from objectsense.pipeline import PerceptionPipeline
from objectsense.pose import PnPPoseEstimator
from objectsense.rerun_logger import RerunLogger
from objectsense.renderer import SyntheticScene, default_intrinsics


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
        scene = SyntheticScene(intr, n_objects=args.n_objects, seed=0)
        source = SyntheticCameraSource(
            scene, moving=args.moving, noise_std=1.0, fps=args.fps
        )
        marker_half = scene.boxes[0].marker_half
        marker_classes = scene.marker_classes
    else:
        source = WebcamCameraSource(args.index, intr, fps=args.fps)
        marker_half = 0.04  # 8 cm printed marker default
        marker_classes = None

    detector = ArucoDetector(marker_classes=marker_classes)
    estimator = PnPPoseEstimator(marker_half)
    logger = RerunLogger(app_id=args.app_id, rrd_path=args.rrd)

    pipeline = PerceptionPipeline(source, detector, estimator, logger=logger)
    results = pipeline.run(n_frames=args.frames, fps=args.fps)

    n_det = sum(len(r.detections) for r in results)
    print(f"processed {len(results)} frames, {n_det} detections total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
