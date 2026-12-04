"""End-to-end perception pipeline: source -> detector -> poses -> logging."""
from __future__ import annotations

import time

from .types import PerceptionResult


class PerceptionPipeline:
    """Runs frame acquisition, detection and pose estimation in a loop."""

    def __init__(
        self,
        frame_source,
        detector,
        pose_estimator,
        logger=None,
        verbose: bool = True,
    ):
        self.source = frame_source
        self.detector = detector
        self.pose_estimator = pose_estimator
        self.logger = logger
        self.verbose = verbose
        self.results: list = []

    def process_frame(self, frame) -> PerceptionResult:
        """Detect and estimate poses for a single frame."""
        detections = self.detector.detect_frame(frame) \
            if hasattr(self.detector, "detect_frame") else self.detector.detect(frame.image)
        poses = self.pose_estimator.estimate_frame(frame, detections)
        return PerceptionResult(
            frame_id=frame.frame_id,
            timestamp_ns=frame.timestamp_ns,
            detections=detections,
            poses=poses,
        )

    def run(self, n_frames: int | None = None, fps: float | None = None):
        """Process frames until the source is exhausted or n_frames reached.

        Returns the list of PerceptionResults.
        """
        self.source.open()
        period = 1.0 / fps if fps else 0.0
        n = 0
        try:
            while True:
                if n_frames is not None and n >= n_frames:
                    break
                frame = self.source.read()
                if frame is None:
                    break
                result = self.process_frame(frame)
                self.results.append(result)
                if self.logger is not None:
                    self.logger.log_frame(frame)
                    self.logger.log_detections(frame.frame_id, result.detections)
                    self.logger.log_poses(frame.frame_id, result.poses)
                if self.verbose:
                    ids = ",".join(d.object_id for d in result.detections) or "-"
                    print(
                        f"[frame {result.frame_id}] detections={len(result.detections)} "
                        f"({ids}) poses={len(result.poses)}"
                    )
                n += 1
                if period:
                    time.sleep(period)
        finally:
            self.source.close()
        return self.results
