# objectsense

Camera -> object recognition -> 6-DOF pose estimation. The action stage
(grasping, arm control, imitation) is intentionally out of scope: this
package covers only perception (frame acquisition, detection, pose).

## Usage

```bash
# from this directory, with the repo venv
/home/clanka/repo/.venv/bin/python -m pytest tests/

# Record the synthetic pipeline and write one scene snapshot per frame.
python scripts/run_pipeline.py --source synthetic --frames 30 --rrd run.rrd --jsonl scene.jsonl

# Provide measured object dimensions for webcam tracking.
python scripts/run_pipeline.py --source webcam --index 0 --object-sizes sizes.json --jsonl webcam.jsonl
```

Both detections and tracked poses expose `size_m`, the full x, y, z extents
along the object's own axes in metres. Synthetic sizes come from the rendered
geometry and use `size_source: "mesh_bounds"`. Webcam sizes can be supplied
per marker ID in a JSON file such as `{"0": [0.06, 0.06, 0.12]}` and use
`size_source: "calibrated_model"`. Objects without size calibration have
null size and source.

Each JSONL entry is a scene snapshot with `frame_id: "camera"`, a frame index,
and an `objects` array. Each object has an ID, a tag, a camera-from-object
4×4 transform and its size fields. The same snapshot is available from
`PerceptionResult.scene_snapshot()`.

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
  and returns `None` for failed poses. The pipeline omits failed pairs.
- `rerun_logger.py` — `RerunLogger`: image (JPEG-compressed), Pinhole,
  Boxes2D detections, Transform3D poses with sized Boxes3D per object,
  scalar confidences. Writes .rrd or connects/spawns.
- `pipeline.py` — `PerceptionPipeline`: source -> detect -> pose -> log,
  one-line summary per frame, fps throttling, n_frames limit.

Camera frame follows the OpenCV convention: +Z forward, +X right, +Y down.

## Notes

- The action stage (M4-M6 of the Baxter action-imitation pipeline) is
  deliberately not implemented here.
- MuJoCo is listed as an optional dependency (`pip install -e .[sim]`) but
  is not used by the current renderer.
