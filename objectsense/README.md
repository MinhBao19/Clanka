# objectsense

Camera -> object recognition -> 6-DOF pose estimation. The action stage
(grasping, arm control, imitation) is intentionally out of scope: this
package covers only perception (frame acquisition, detection, pose).

## Usage

```bash
# from this directory, with the repo venv
/home/clanka/repo/.venv/bin/python -m pytest tests/

# run the synthetic pipeline, log to Rerun
python scripts/run_pipeline.py --source synthetic --frames 30 --rrd run.rrd

# webcam (requires /dev/videoN)
python scripts/run_pipeline.py --source webcam --index 0
```

## Design

- `types.py` — frozen dataclasses: `CameraIntrinsics` (+K matrix),
  `Frame`, `Detection` (bbox, mask, confidence), `ObjectPose` (4x4 matrix,
  scipy `Rotation`), `PerceptionResult` (detections matched 1:1 with poses
  by object_id).
- `renderer.py` — `SyntheticScene`: textured boxes in 3D, each with a
  unique ArUco (DICT_6X6_50) marker on its +Z face. Pure-numpy pinhole
  projection with painter-ordered `cv2.fillPoly` rasterisation; optional
  Gaussian pixel noise. Also provides ground-truth poses.
- `camera.py` — `CameraSource` ABC; `SyntheticCameraSource` (fixed or
  moving camera); `WebcamCameraSource` (cv2.VideoCapture, clear
  RuntimeError if no device).
- `detector.py` — `ArucoDetector`: DICT_6X6_50 via the modern
  `cv2.aruco.ArucoDetector` API; vectorised corner handling; marker-id ->
  object-class map; Detection with bbox, filled-quad mask, confidence.
- `pose.py` — `PnPPoseEstimator`: `cv2.solvePnP` (SQPNP) on the known 3D
  marker corner layout; confidence = 1/(1+mean reprojection error);
  `estimate_frame` preserves strict 1:1 ordering with the detections
  (failures become status='pnp_failed', never dropped).
- `rerun_logger.py` — `RerunLogger`: image (JPEG-compressed), Pinhole,
  Boxes2D detections, Transform3D poses per object, scalar confidences;
  writes .rrd or connects/spawns; import-failure safe (no-op).
- `pipeline.py` — `PerceptionPipeline`: source -> detect -> pose -> log,
  one-line summary per frame, fps throttling, n_frames limit.

Camera frame follows the OpenCV convention: +Z forward, +X right, +Y down.

## Notes

- The action stage (M4-M6 of the Baxter action-imitation pipeline) is
  deliberately not implemented here.
- MuJoCo is listed as an optional dependency (`pip install -e .[sim]`) but
  is not used by the current renderer.
