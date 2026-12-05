"""End-to-end perception pipeline: read -> detect -> pose -> log."""

from __future__ import annotations

import time
from typing import Callable, Optional, Protocol

from .camera import CameraSource
from .detector import ArucoDetector
from .rerun_logger import RerunLogger
from .types import Detection, PerceptionResult


class PoseEstimator(Protocol):
    def estimate_frame(self, frame, detections) -> list: ...


class PerceptionPipeline:
    """Runs frame source -> detector -> pose estimator -> (optional) logger."""

    def __init__(
        self,
        frame_source: CameraSource,
        detector: ArucoDetector,
        pose_estimator: PoseEstimator,
        logger: Optional[RerunLogger] = None,
        verbose: bool = True,
    ):
        self.frame_source = frame_source
        self.detector = detector
        self.pose_estimator = pose_estimator
        self.logger = logger
        self.verbose = verbose
        self.results: list[PerceptionResult] = []

    def process_frame(self, frame) -> PerceptionResult:
        """Detect + estimate poses for one frame; detections and poses are
        matched 1:1 by construction (same length and order)."""
        detections: list[Detection] = self.detector.detect(frame)
        poses_raw = self.pose_estimator.estimate_frame(frame, detections)
        # Drop pairs where the pose failed so detections/poses stay 1:1.
        pairs = [
            (d, p) for d, p in zip(detections, poses_raw) if p is not None
        ]
        detections_ok = [d for d, _ in pairs]
        poses_ok = [p for _, p in pairs]
        result = PerceptionResult(
            frame_id=frame.frame_id,
            timestamp_ns=frame.timestamp_ns,
            detections=tuple(detections_ok),
            poses=tuple(poses_ok),
        )
        self.results.append(result)
        return result

    def run(
        self,
        n_frames: int | None = None,
        fps: float | None = None,
        *,
        on_result: Callable[[PerceptionResult], None] | None = None,
    ) -> list[PerceptionResult]:
        """Run the loop until the source closes or ``n_frames`` processed.

        ``fps`` throttles the loop (sleeps to maintain the target rate).
        ``on_result`` receives each processed frame as it becomes available.
        """
        self.frame_source.open()
        try:
            processed = 0
            last_t = None
            period = (1.0 / fps) if fps else 0.0
            while n_frames is None or processed < n_frames:
                if period and last_t is not None:
                    elapsed = time.monotonic() - last_t
                    if elapsed < period:
                        time.sleep(period - elapsed)
                last_t = time.monotonic()

                frame = self.frame_source.read()
                if frame is None:
                    break
                result = self.process_frame(frame)
                if on_result is not None:
                    on_result(result)
                if self.logger is not None:
                    self.logger.log_result(frame, result)
                if self.verbose:
                    ids = ",".join(result.object_ids) if result.detections else "-"
                    print(
                        f"[frame {result.frame_id:04d}] "
                        f"objects=[{ids}] poses={len(result.poses)}"
                    )
                processed += 1
        finally:
            self.frame_source.close()
            if self.logger is not None:
                self.logger.save()
        return self.results
