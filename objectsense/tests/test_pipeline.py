"""Tests for the objectsense perception pipeline using the synthetic scene
as ground truth."""
from __future__ import annotations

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
from objectsense.renderer import SceneObject, SyntheticScene, default_intrinsics
from objectsense.types import Frame, PerceptionResult

# Table-top scene: camera 0.5 m above the objects looking straight down
# (camera +Z along world -Z), objects' +Z (marker) faces pointing up at it.
CAM_T_WC = np.array(
    [[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float
)  # camera-to-world rotation
CAM_P_WC = np.array([0.0, 0.0, 0.5])


def cam_pose_cw() -> np.ndarray:
    """camera-from-world 4x4 for the downward camera."""
    T = np.eye(4)
    T[:3, :3] = CAM_T_WC
    T[:3, 3] = CAM_P_WC
    return np.linalg.inv(T)


def _world_pose(i: int) -> np.ndarray:
    """Five boxes resting at z=0, lined up along world +X, identity yaw so
    the +Z (marker) face points up."""
    T = np.eye(4)
    # Spacing keeps all five 0.09 m boxes fully inside the 640x480 frame
    # (camera at 0.5 m, fx=550: ~0.52 m visible width at the table plane).
    xs = [-0.16, -0.08, 0.0, 0.08, 0.16]
    T[:3, 3] = [xs[i], 0.0, 0.045]
    return T


def _build_scene(noise_std: float = 0.0) -> SyntheticScene:
    intr = default_intrinsics()
    objects = [
        SceneObject(
            marker_id=i,
            object_class=cls,
            size=(0.09, 0.09, 0.09),
            world_pose=_world_pose(i),
        )
        for i, cls in enumerate(["can", "cup", "box", "book", "bottle"])
    ]
    return SyntheticScene(
        objects=objects, intrinsics=intr, noise_std=noise_std, rng_seed=3
    )


def _frame_of(img, scene, fid: int = 0) -> Frame:
    return Frame(
        image=img,
        timestamp_ns=time.time_ns(),
        frame_id=fid,
        intrinsics=scene.intrinsics,
    )


def _central(gt) -> tuple:
    """Ground-truth entry for the object nearest the optical axis (x~0)."""
    return min(gt.items(), key=lambda kv: abs(kv[1].position[0]))


@pytest.fixture(scope="module")
def scene():
    return _build_scene()


@pytest.fixture(scope="module")
def rendered(scene):
    img, gt = scene.render(cam_pose_cw())
    return img, gt


class TestSyntheticScene:
    def test_render_shape(self, scene, rendered):
        img, gt = rendered
        H, W = scene.intrinsics.height, scene.intrinsics.width
        assert img.shape[:2] == (H, W)
        assert img.dtype == np.uint8
        assert len(gt) == 5

    def test_gt_nonzero_distance(self, rendered):
        _, gt = rendered
        for oid, pose in gt.items():
            assert np.linalg.norm(pose.position) > 0.01


class TestDetector:
    def test_finds_every_placed_marker(self, scene, rendered):
        img, _ = rendered
        CLASSES = {0: "can", 1: "cup", 2: "box", 3: "book", 4: "bottle"}
        det = ArucoDetector(marker_classes=CLASSES)
        dets = det.detect(_frame_of(img, scene))
        found = {d.object_id for d in dets}
        expected = {f"{o.object_class}_{o.marker_id}" for o in scene.objects}
        assert found == expected, f"found={found} expected={expected}"

    def test_detection_fields(self, scene, rendered):
        img, _ = rendered
        CLASSES = {0: "can", 1: "cup", 2: "box", 3: "book", 4: "bottle"}
        det = ArucoDetector(marker_classes=CLASSES)
        dets = det.detect(_frame_of(img, scene))
        H, W = img.shape[:2]
        for d in dets:
            x0, y0, x1, y1 = d.bbox_xyxy
            assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
            assert d.mask is not None and d.mask.sum() > 0
            cx, cy = d.center_px
            assert x0 <= cx <= x1
            assert d.diagonal_px > 4

    def test_calibrated_size_is_per_marker_and_optional(self, scene, rendered):
        img, _ = rendered
        frame = _frame_of(img, scene)
        detector = ArucoDetector(marker_sizes_m={0: [0.07, 0.08, 0.14]})
        detections = {d.object_id: d for d in detector.detect(frame)}
        assert detections["can_0"].size_m == (0.07, 0.08, 0.14)
        assert detections["can_0"].size_source == "calibrated_model"
        assert detections["cup_1"].size_m is None
        assert detections["cup_1"].size_source is None
        estimator = PnPPoseEstimator(marker_points_fn=scene.marker_corners_3d)
        pose = estimator.estimate(detections["can_0"], frame)
        assert pose is not None
        assert pose.size_m == detections["can_0"].size_m
        assert pose.size_source == "calibrated_model"

    @pytest.mark.parametrize("size", [[0.07, 0.1], [0.07, 0.0, 0.14], [0.07, 0.08, np.inf]])
    def test_invalid_calibrated_size(self, size):
        with pytest.raises(ValueError, match="marker 0"):
            ArucoDetector(marker_sizes_m={0: size})


class TestPose:
    def test_pnp_matches_ground_truth(self, scene, rendered):
        img, gt = rendered
        CLASSES = {0: "can", 1: "cup", 2: "box", 3: "book", 4: "bottle"}
        det = ArucoDetector(marker_classes=CLASSES)
        frame = _frame_of(img, scene)
        dets = det.detect(frame)
        est = PnPPoseEstimator(marker_points_fn=scene.marker_corners_3d)
        poses = est.estimate_frame(frame, dets)
        # strict 1:1 correspondence and ordering
        assert len(poses) == len(dets)
        assert all(p is not None for p in poses)
        assert [d.object_id for d in dets] == [p.object_id for p in poses]
        oid, gtp = _central(gt)
        estp = next(p for p in poses if p.object_id == oid)
        pos_err = np.linalg.norm(estp.position - gtp.position)
        q_est = Rotation.from_matrix(estp.rotation).as_quat()
        q_gt = Rotation.from_matrix(gtp.rotation).as_quat()
        if np.dot(q_est, q_gt) < 0:
            q_est = -q_est
        rot_err_deg = np.degrees(
            2 * np.arccos(np.clip(abs(np.dot(q_est, q_gt)), -1, 1))
        )
        # ArUco corner localisation at ~96 px/quad gives ~2-3 px jitter;
        # at 0.46 m with fx=550 that is ~8-10 mm and a few degrees. This is
        # the honest achievable accuracy of marker-based PnP at this range.
        assert pos_err < 0.015, f"{oid}: position error {pos_err*1000:.2f} mm"
        assert rot_err_deg < 8.0, f"{oid}: rotation error {rot_err_deg:.2f} deg"

    def test_estimate_frame_failures_not_dropped(self, scene):
        img, _ = scene.render(cam_pose_cw())
        CLASSES = {0: "can", 1: "cup", 2: "box", 3: "book", 4: "bottle"}
        det = ArucoDetector(marker_classes=CLASSES)
        frame = _frame_of(img, scene)
        dets = det.detect(frame)
        # marker_points_fn that knows nothing -> all None, list still 1:1
        est = PnPPoseEstimator(
            marker_points_fn=lambda mid: (_ for _ in ()).throw(KeyError(mid))
        )
        poses = est.estimate_frame(frame, dets)
        assert len(poses) == len(dets)
        assert all(p is None for p in poses)


class TestPipeline:
    def test_mesh_extents_are_exported_in_object_coordinates(self):
        scene = SyntheticScene()
        scene.add_box(0, "can", (-0.09, 0.0, 0.07), (0.0, 0.0, 0.3), size=(0.06, 0.08, 0.14))
        scene.add_box(1, "can", (0.09, 0.0, 0.055), size=(0.08, 0.07, 0.11))
        source = SyntheticCameraSource(scene, camera_pose=cam_pose_cw(), n_frames=1)
        detector = ArucoDetector(
            marker_classes={0: "can", 1: "can"}, marker_sizes_m={0: [0.5, 0.5, 0.5]}
        )
        estimator = PnPPoseEstimator(marker_points_fn=scene.marker_corners_3d)
        pipeline = PerceptionPipeline(source, detector, estimator, verbose=False)
        snapshots = []
        result, = pipeline.run(on_result=lambda result: snapshots.append(result.scene_snapshot()))

        snapshot, = snapshots
        assert snapshot["frame_id"] == "camera"
        assert snapshot["frame_index"] == result.frame_id
        assert snapshot["timestamp_ns"] == result.timestamp_ns
        assert set(result.object_ids) == {"can_0", "can_1"}
        extents = {obj.object_id: obj.size for obj in scene.objects}
        _, ground_truth = scene.render(cam_pose_cw())
        for det, pose, item in zip(result.detections, result.poses, snapshot["objects"]):
            assert item["object_id"] == pose.object_id == det.object_id
            assert item["tag"] == "can"
            assert pose.size_m == det.size_m == extents[det.object_id]
            assert item["size_m"] == list(pose.size_m)
            assert item["size_source"] == pose.size_source == det.size_source == "mesh_bounds"
            np.testing.assert_allclose(item["transform"], pose.matrix)
            expected_pose = ground_truth[pose.object_id]
            np.testing.assert_allclose(pose.position, expected_pose.position, atol=0.015)
            angle_error = Rotation.from_matrix(pose.rotation @ expected_pose.rotation.T).magnitude()
            assert np.degrees(angle_error) < 8

    def test_pipeline_synthetic(self, scene):
        CLASSES = {0: "can", 1: "cup", 2: "box", 3: "book", 4: "bottle"}
        det = ArucoDetector(marker_classes=CLASSES)
        est = PnPPoseEstimator(marker_points_fn=scene.marker_corners_3d)
        src = SyntheticCameraSource(
            scene, camera_pose=cam_pose_cw(), n_frames=None
        )
        pipe = PerceptionPipeline(src, det, est, logger=None, verbose=False)
        results = pipe.run(n_frames=2, fps=1000)
        assert len(results) == 2
        for r in results:
            assert isinstance(r, PerceptionResult)
            assert len(r.detections) == len(r.poses)
            assert len(r.detections) == 5

    def test_webcam_open_behaviour(self):
        has_dev = list(Path("/dev").glob("video*"))
        src = WebcamCameraSource(0)
        if not has_dev:
            # No device: open() must raise a clear RuntimeError.
            with pytest.raises(RuntimeError):
                src.open()
        else:
            # Device present: open() should succeed (tested elsewhere).
            src.open()
            src.close()


class TestRerunLogger:
    def test_smoke_rrd(self, scene, tmp_path, monkeypatch):
        import rerun as rr

        log = rr.log
        object_logs = {}

        def capture_log(entity, *components, **kwargs):
            if entity.startswith("objects/"):
                object_logs[entity] = components
            return log(entity, *components, **kwargs)

        monkeypatch.setattr(rr, "log", capture_log)
        rrd = tmp_path / "run.rrd"
        logger = RerunLogger(app_id="objectsense-test", rrd_path=str(rrd))
        CLASSES = {0: "can", 1: "cup", 2: "box", 3: "book", 4: "bottle"}
        det = ArucoDetector(marker_classes=CLASSES)
        source = SyntheticCameraSource(scene, camera_pose=cam_pose_cw(), n_frames=1)
        with source:
            frame = source.read()
        dets = det.detect(frame)
        est = PnPPoseEstimator(marker_points_fn=scene.marker_corners_3d)
        poses = est.estimate_frame(frame, dets)
        logger.log_frame(frame)
        logger.log_detections(frame, dets)
        logger.log_poses(frame, poses)
        logger.save()
        assert rrd.exists() and rrd.stat().st_size > 0
        assert len(object_logs) == len(scene.objects)
        for pose in poses:
            transform, box = object_logs[f"objects/{pose.object_id}"]
            np.testing.assert_allclose(transform.translation.as_arrow_array().to_pylist(), [pose.position])
            assert transform.relation.as_arrow_array().to_pylist() == [rr.TransformRelation.ParentFromChild.value]
            np.testing.assert_allclose(box.half_sizes.as_arrow_array().to_pylist(), [np.array(pose.size_m) / 2])
