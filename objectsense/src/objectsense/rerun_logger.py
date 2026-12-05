"""Rerun visualisation logger for frames, detections and poses.

Import failures are handled gracefully: if rerun-sdk is missing, a
``RerunUnavailable`` warning is raised once and the logger becomes a no-op.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

try:
    import rerun as rr

    RERUN_AVAILABLE = True
    _RR_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover - exercised only w/o rerun-sdk
    rr = None
    RERUN_AVAILABLE = False
    _RR_IMPORT_ERROR = exc


class RerunLogger:
    """Logs perception results to a Rerun recording (live or .rrd file).

    Parameters
    ----------
    app_id:
        Rerun application id (used when spawning/connecting live viewers).
    spawn:
        If true, spawn a live Rerun viewer process.
    connect_grpc:
        Optional grpc address to connect an already-running viewer.
    rrd_path:
        Optional path; when given (and spawn/connect are unset), the logger
        records to a file instead of a live session. Call :meth:`save` when
        done to flush and write the footer.
    """

    def __init__(
        self,
        app_id: str = "objectsense",
        spawn: bool = False,
        connect_grpc: Optional[str] = None,
        rrd_path: str | Path | None = None,
    ):
        self.app_id = app_id
        self.rrd_path = Path(rrd_path) if rrd_path is not None else None
        self._pinhole_logged = False
        self.enabled = RERUN_AVAILABLE
        self.recording = None
        if not RERUN_AVAILABLE:
            warnings.warn(
                f"rerun-sdk not available ({_RR_IMPORT_ERROR}); "
                "RerunLogger will silently no-op.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        kwargs = {}
        if connect_grpc:
            kwargs["connect_grpc"] = connect_grpc
        self.recording = rr.RecordingStream(application_id=app_id)
        if connect_grpc:
            self.recording.connect_grpc(connect_grpc)
        elif spawn:
            self.recording.spawn()
        elif self.rrd_path is not None:
            if self.rrd_path.parent and not self.rrd_path.parent.exists():
                self.rrd_path.parent.mkdir(parents=True, exist_ok=True)
            self.recording.save(self.rrd_path)  # type: ignore[arg-type]
        else:
            # in-process buffered stream usable with rr.save later
            pass

    # -- helpers -----------------------------------------------------------------

    def _ts(self, frame):
        rr.set_time("frame", sequence=frame.frame_id, recording=self.recording)
        rr.set_time(
            "clock", timestamp=frame.timestamp_ns / 1e9, recording=self.recording
        )

    # -- logging -------------------------------------------------------------------

    def log_frame(self, frame) -> None:
        """Log the camera image (JPEG-compressed) at ``camera/image``."""
        if not self.enabled:
            return
        self._ts(frame)
        rr.log(
            "camera/image",
            rr.Image(frame.image).compress(jpeg_quality=75),
            recording=self.recording,
        )
        if not self._pinhole_logged:
            intr = frame.intrinsics
            rr.log(
                "camera/image",
                rr.Pinhole(
                    resolution=[intr.width, intr.height],
                    focal_length=[intr.fx, intr.fy],
                    principal_point=[intr.cx, intr.cy],
                    camera_xyz=rr.ViewCoordinates.RDF,
                ),
                recording=self.recording,
            )
            self._pinhole_logged = True

    def log_detections(self, frame, detections: Sequence) -> None:
        """Log 2D bounding boxes with object-id labels."""
        if not self.enabled or not detections:
            return
        self._ts(frame)
        boxes = []
        labels = []
        for d in detections:
            x1, y1, x2, y2 = d.bbox_xyxy
            boxes.append([x1, y1, x2 - x1, y2 - y1])  # XYWH
            labels.append(d.object_id)
        rr.log(
            "camera/detections",
            rr.Boxes2D(
                array=np.asarray(boxes, dtype=np.float32),
                array_format=rr.Box2DFormat.XYWH,
                labels=labels,
            ),
            recording=self.recording,
        )

    def log_poses(self, frame, poses: Sequence) -> None:
        """Log each camera-frame pose and its object-local size when known."""
        if not self.enabled:
            return
        self._ts(frame)
        for p in poses:
            if p is None:
                continue
            half_sizes = [[extent / 2.0 for extent in p.size_m]] if p.size_m is not None else []
            rr.log(
                f"objects/{p.object_id}",
                rr.Transform3D(
                    translation=p.position,
                    rotation=rr.Quaternion(xyzw=p.quaternion_xyzw),
                    relation=rr.TransformRelation.ParentFromChild,
                ),
                rr.Boxes3D.from_fields(half_sizes=half_sizes),
                recording=self.recording,
            )

    def log_confidences(self, frame, poses: Sequence) -> None:
        """Log a scalar time series of per-object pose confidence."""
        if not self.enabled:
            return
        self._ts(frame)
        for p in poses:
            if p is None:
                continue
            rr.log(
                f"confidence/{p.object_id}",
                rr.Scalars(float(p.confidence)),
                recording=self.recording,
            )

    def log_result(self, frame, result) -> None:
        """Convenience: log frame + detections + poses + confidences."""
        self.log_frame(frame)
        self.log_detections(frame, result.detections)
        self.log_poses(frame, result.poses)
        self.log_confidences(frame, result.poses)

    # -- lifecycle --------------------------------------------------------------

    def save(self) -> None:
        """Flush to the .rrd file (only meaningful in file mode)."""
        if not self.enabled:
            return
        self.recording.flush(timeout_sec=5.0)
        self.recording.disconnect()
        self.recording = None
