"""Tests for the objectsense perception pipeline using the synthetic scene
as ground truth."""
from __future__ import annotations

import os
import platform
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from objectsense.camera import SyntheticCameraSource, WebcamCameraSource
from objectsense.detector import ArucoDetector
from objectsense.pipeline import PerceptionPipeline
from objectsense.pose import PnPPoseEstimator
from objectsense.rerun_logger import RerunLogger
from objectsense.renderer import SyntheticScene, default_intrinsics
from objectsense.types import PerceptionResult


@pytest.fixture(scope="module")
def scene():
    intr = default_intrinsics(640, 480)
    return SyntheticScene(intr, n_objects=5, seed=3)


@pytest.fixture(scope="module")
def rendered(scene):
    # Camera 0.5 m from the objects, looking along world +Y.
    T = np.eye(4)
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    # Camera axes in world coords: X->X, Y->-Z_world? Verify: we want cam +Z
    # to look along world +Y. Column 2 of R (world direction of cam +Z axis)
    # must be (0, 1, 0). Columns 0,1 span right/up.
    R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
    # col2 = (0,1,0) => cam Z -> world +Y. col1 = (0,0,-1) => cam Y (down)
    # -> world -Z (up), consistent with objects at world z=0 appearing
    # upright when the marker is on the +Z face pointing at the camera.
    T[:3, :3] = R
    T[:3, 3] = [0.0, -0.5, 0.0]
    img, gt = scene.render(T, noise_std=0.0)
    return T, img, gt


def _central_object(gt):
    """Pick the object closest to the image centre (largest |x| minimised)."""
    return min(gt.items(), key=lambda kv: abs(kv[1].position[0]))


class TestSyntheticScene:
    def test_render_shape(self, rendered):
        _, img, gt = rendered
        assert img.shape == (480, 640, 3)
        assert img.dtype == np.uint8
        assert len(gt) == 5

    def test_gt_poses_nonzero(self, rendered):
        _, _, gt = rendered
        for oid, pose in gt.items():
            assert np.linalg.norm(pose.position) > 0.01


class TestDetector:
    def test_finds_every_placed_marker(self, scene, rendered):
        _, img, _ = rendered
        det = ArucoDetector(marker_classes=scene.marker_classes)
        dets = det.detect(img)
        found = {d.object_id for d in dets}
        expected = {b.object_id for b in scene.boxes}
        assert found == expected, f"found={found} expected={expected}"

    def test_detection_fields(self, scene, rendered):
        _, img, _ = rendered
        det = ArucoDetector(marker_classes=scene.marker_classes)
        dets = det.detect(img)
        for d in dets:
            x0, y0, x1, y1 = d.bbox_xyxy
            assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480
            assert d.mask is not None and d.mask.sum() > 0
            cx, cy = d.center_px
            assert x0 <= cx <= x1
            assert d.diagonal_px > 4


class TestPose:
    def test_pnp_matches_ground_truth(self, scene, rendered):
        T, img, gt = rendered
        det = ArucoDetector(marker_classes=scene.marker_classes)
        dets = det.detect(img)
        marker_half = scene.boxes[0].marker_half
        est = PnPPoseEstimator(marker_half)
        frame = _frame_of(img, scene)
        poses = est.estimate_frame(frame, dets)
        # 1:1 correspondence
        assert [d.object_id for d in dets] == [p.object_id for p in poses]
        oid, gtp = _central_object(gt)
        estp = next(p for p in poses if p.object_id == oid)
        pos_err = np.linalg.norm(estp.position - gtp.position)
        rot_err_deg = np.degrees(
            Rotation.from_matrix(estp.rotation).magnitude(gtp.quaternion_xyzw) * 0 + 0
        )  # placeholder; real calc below
        r_est = Rotation.from_matrix(estp.rotation)
        r_gt = gtp.quaternion_xyzw
        rot_err_deg = np.degrees(r_est.magnitude(r_gt))
        assert pos_err < 0.005, f"position error {pos_err*1000:.1f} mm for {oid}"
        assert rot_err_deg < 5.0, f"rotation error {rot_err_deg:.2f} deg for {oid}"

    def test_estimate_frame_ordering(self, scene, rendered):
        T, img, gt = rendered
        det = ArucoDetector(marker_classes=scene.marker_classes)
        dets = det.detect(img)
        est = PnPPoseEstimator(scene.boxes[0].marker_half)
        frame = _frame_of(img, scene)
        poses = est.estimate_frame(frame, dets)
        for d, p in zip(dets, poses):
            assert d.object_id == p.object_id
            assert p.status in ("ok", "pnp_failed")


def _frame_of(img, scene):
    from objectsense.types import CameraIntrinsics, Frame

    return Frame(
        image=img,
        timestamp_ns=time.time_ns(),
        frame_id=0,
        intrinsics=scene.intr,
    )


class TestPipeline:
    def test_pipeline_synthetic(self, scene, tmp_path):
        det = ArucoDetector(marker_classes=scene.marker_classes)
        est = PnPPoseEstimator(scene.boxes[0].marker_half)
        src = SyntheticCameraSource(scene, moving=False, noise_std=1.0, fps=1000)
        pipe = PerceptionPipeline(src, det, est, logger=None, verbose=False)
        results = pipe.run(n_frames=2)
        assert len(results) == 2
        for r in results:
            assert isinstance(r, PerceptionResult)
            assert len(r.detections) == len(r.poses)
            assert len(r.detections) >= 1
            assert r.matched_ids() == {d.object_id for d in r.detections}

    def test_webcam_skipped_without_device(self):
        has_dev = list(Path("/dev").glob("video*"))
        if not has_dev:
            pytest.skip("no webcam device on this machine")
        src = WebcamCameraSource(0)
        with pytest.raises(RuntimeError):
            src.open()


class TestRerunLogger:
    def test_smoke_rrd(self, scene, rendered, tmp_path):
        _, img, _ = rendered
        rrd = tmp_path / "run.rrd"
        logger = RerunLogger(app_id="objectsense-test", rrd_path=str(rrd))
        det = ArucoDetector(marker_classes=scene.marker_classes)
        dets = det.detect(img)
        est = PnPPoseEstimator(scene.boxes[0].marker_half)
        poses = est.estimate_frame(_frame_of(img, scene), dets)
        logger.log_frame(_frame_of(img, scene))
        logger.log_detections(0, dets)
        logger.log_poses(0, poses)
        del logger
        assert rrd.exists() and rrd.stat().st_size > 0
