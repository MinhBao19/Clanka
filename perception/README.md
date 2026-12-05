# Clanka — Environmental Perception

Environmental perception module for Baxter, providing AI-based object recognition and approximate physical distance estimation using a standard RGB camera.

## Supported objects

- Red Bull / soda can (`soda_can`)
- Paper drinking cup (`cup`)

## Features

- Configurable RGB camera input
- YOLO-World open-vocabulary object detection
- Bounding boxes and image coordinates
- Known-object-height distance estimation
- Camera focal length calibration
- Approximate 3D camera-relative coordinates
- JSON scene observations

## Installation

Python 3.13 or 3.14 is recommended. Python 3.14 has been used successfully during development on Windows.

From the repository root:

```bash
cd perception
```

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Ubuntu

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

Model weights are downloaded automatically during initialisation. Internet access is required for the first setup.

## Step 1 — Configure the camera

Edit `config/camera.yaml`.

Set `source` to the appropriate camera index, video file or compatible stream URL.

Use `backend: auto` initially. On Ubuntu, `v4l2` may also be appropriate for USB cameras.

Test the camera:

```bash
python tools/camera_test.py
```

## Step 2 — Verify object recognition

```bash
python tools/detector_test.py
```

Place the soda can and paper cup in the camera's field of view.

## Step 3 — Configure physical object dimensions

Edit `config/objects.yaml`.

Measure the actual height and diameter of each object. All dimensions must be specified in metres.

## Step 4 — Calibrate Baxter's camera

1. Mount the workspace camera securely.
2. Position the camera approximately horizontally for known-height distance estimation.
3. Place one upright soda can centrally in the camera image.
4. Measure the optical-axis distance from the camera to the can's centre axis.
5. Run the calibration script using the measured distance.

For example, at 50 cm:

```bash
python tools/calibrate_focal.py --distance 0.50
```

Click the camera window and press Space.

The script collects 20 samples and saves the estimated focal length and camera resolution to `config/depth.yaml`.

Recalibrate if the camera, resolution, zoom or relevant optical settings change.

## Step 5 — Run physical distance estimation

```bash
python tools/distance_test.py
```

### Controls

| Key | Action |
|---|---|
| Q / Escape | Quit |
| J | Print JSON observation |
| S | Save observation and image |
| Ctrl+C | Stop from terminal |

## Coordinate convention

Without an optical-to-base calibration the service reports camera optical coordinates:

- X: right
- Y: down
- Z: forward

Physical coordinates and distances are expressed in metres. Bounding boxes remain in pixels.

## Current limitations

- Distance estimation assumes known object heights.
- Objects should be upright, fully visible and approximately parallel to the image plane.
- Occlusion and object tilting can introduce significant errors.
- With measured optical-to-base calibration or the ROS calibration service, live detections report Baxter-base positions. The controller requires these positions for a camera scene.
- Position accuracy must be independently validated before commanding Baxter.
- A successful depth calculation does not certify a position as safe for manipulation.

The perception module provides environmental observations only. Reasoning, action generation and robot execution are handled by separate modules.