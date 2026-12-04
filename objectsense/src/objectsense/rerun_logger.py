"""Rerun logging for frames, detections and poses.

Import errors are handled gracefully: if rerun-sdk is unavailable the logger
becomes a no-op, so the rest of the pipeline keeps working.
"""
from __future__ import annotations

import numpy as np

try:
    import rerun as rr

    HAS_RERUN = True
except ImportError:  # pragma: no cover - exercised only without rerun installed
    rr = None
    HAS_RERUN = False


class RerunLogger:
    """Logs perception data to a Rerun viewer or .rrd file."""

    def __init__(
        self,
        app_id: str = "objectsense",
        spawn: bool = False,
        connect_grpc: str | None = None,
        rrd_path: str | None = None,
    ):
        self.app_id = app_id
        self.enabled = HAS_RERUN
        self._pinhole_logged = False
        if not self.enabled:
            return
        if rrd_path is not None:
            rr.init(app_id, spawn=spawn)
            rr.save(rrd_path)
        else:
            rr.init(app_id, spawn=spawn)
            if connect_grpc:
                rr.connect_grpc(connect_grpc)

    # ------------------------------------------------------------------ frames
    def log_frame(self, frame) -> None:
        """Log the camera image with a temporal time-sequence timeline."""
        if not self.enabled:
            return
        rr.set_time_sequence("frame", frame.frame_id)
        img = np.ascontiguousarray(frame.image[..., ::-1])  # BGR -> RGB
        rr.log(
            "camera/image",
            rr.Image(img).compress(jpeg_quality=75),
        )
        self.log_pinhole(frame.intrinsics)

    def log_pinhole(self, intr) -> None:
        """Log the pinhole intrinsics once."""
        if not self.enabled or self._pinhole_logged:
            return
        rr.log(
            "camera/image",
            rr.Pinhole(
                resolution=[intr.width, intr.height],
                focal_length=[intr.fx, intr.fy],
                principal_point=[intr.cx, intr.cy],
            ),
        )
        self._pinhole_logged = True

    # ------------------------------------------------------------- detections
    def log_detections(self, frame_id: int, detections) -> None:
        if not self.enabled or not detections:
            return
        rr.set_time_sequence("frame", frame_id)
        bboxes = []
        labels = []
        for d in detections:
            x0, y0, x1, y1 = d.bbox_xyxy
            bboxes.append([x0, y0, x1 - x0, y1 - y0])  # XYWH
            labels.append(d.object_id)
        rr.log(
            "camera/detections",
            rr.Boxes2D(
                array=np.asarray(bboxes, dtype=np.float32),
                array_format=rr.Box2DFormat.XYWH,
                labels=labels,
            ),
        )

    # ------------------------------------------------------------------ poses
    def log_poses(self, frame_id: int, poses) -> None:
        if not self.enabled or not poses:
            return
        rr.set_time_sequence("frame", frame_id)
        for p in poses:
            q = p.quaternion_xyzw.as_quat()  # xyzw
            rr.log(
                f"objects/{p.object_id}",
                rr.Transform3D(
                    translation=p.position,
                    rotation=rr.Quaternion(xyzw=q),
                    relation=rr.TransformRelation.ChildFromParent,
                ),
            )
            rr.set_time_sequence("frame", frame_id)
            rr.log(
                f"objects/{p.object_id}/confidence",
                rr.Scalar(p.confidence),
            )
