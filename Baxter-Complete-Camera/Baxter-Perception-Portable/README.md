# Baxter camera and depth sensing on the host

Baxter mode reads the ROS 1 head-camera topic directly over Ethernet. The camera
preview, YOLO-World detection, calibration and geometric depth tools run in a
Python virtual environment on the host. Webcam mode uses local OpenCV capture.
The camera launcher needs no Docker image, host ROS installation, RTSP server
or separate FFmpeg process. It does not open or reconfigure cameras on Baxter.

## Install

On Ubuntu 24.04, install the Python and OpenCV runtime dependencies:

```bash
sudo apt install python3.12 python3.12-venv git libgl1 libglib2.0-0t64
```

From the project root:

```bash
cd Baxter-Complete-Camera/Baxter-Perception-Portable
./install.sh
```

Use `./install.sh --preview-only` to skip the detector and its dependencies.
Run `./install.sh` later to add detection, calibration and depth. The full
install uses Git for CLIP. Detection downloads YOLO-World and CLIP weights
on first use. With a supported PyTorch installation, the detector can use CUDA
and falls back to CPU. Set `PYTHON=python3.13` if using Python 3.13.

## Run

| Task | Baxter head camera | Webcam |
|---|---|---|
| Preview | `./run.sh baxter camera` | `./run.sh webcam camera` |
| Detect | `./run.sh baxter detect` | `./run.sh webcam detect` |
| Calibrate at 1.10 m | `./run.sh baxter calibrate 1.1` | `./run.sh webcam calibrate 1.1` |
| Estimate live depth | `./run.sh baxter depth` | `./run.sh webcam depth` |

For Baxter mode, connect Ethernet and ensure the head camera is actively publishing
`sensor_msgs/Image` on `/cameras/head_camera/image`. The laptop must reach the
robot's ROS master and the camera publisher's ROS ports. The host reads the
publisher named by the robot. The default master is `192.168.0.10:11311`,
and the advertised hostname `011403P0006` is mapped to that IP in this process.
No system hostname changes are needed. For a different Baxter:

```bash
BAXTER_IP=192.168.0.20 BAXTER_HOSTNAME=ROBOT_HOSTNAME ./run.sh baxter camera
```

Set `BAXTER_ROS_PORT` or `BAXTER_CAMERA_TOPIC` for a different master port or raw
image topic. The ROS profile rotates images 180° and resizes to 640 × 400, matching
the old gateway's calibration frame. Frame rate follows the camera publisher.

Use Q or Esc to exit a camera window. Add `--frames 10` to the preview command
to verify frame delivery from a terminal without a display. Webcam index 0 is
the default. Use `./run.sh webcam camera --source 1` to try index 1, or pass a local
video file to exercise the capture path without a camera.

Detection uses several beverage-can descriptions and returns them all as
`soda_can`. Glasses, bottles and mugs compete with the can labels during
inference and are excluded from the output. The detector uses a 768-pixel
inference size while keeping boxes in the original camera pixel coordinates. Use
`./run.sh baxter detect --imgsz 640` if you need a faster preview on CPU.
For moving cans, use bright, even light to reduce motion blur at capture.

Press S in detection or depth mode to save the raw frame, annotated preview and
JSON so you can review a missed or mistaken detection. To replay a short clip
without a display, use `./run.sh webcam detect --source clip.mp4 --frames 30`.

## Calibrate and estimate depth

1. Measure the full height of the upright soda can and set `soda_can.height_m`
   in the chosen profile's `objects.yaml`. The default is 0.137 m.
2. Put the whole can near the centre of the image at a measured optical-axis
   depth, for example 1.10 m. Run calibration with that value in metres.
3. Press Space to collect 20 valid detections. Calibration writes the median-based
   focal length and image size to `profiles/baxter/depth.yaml` or
   `profiles/webcam/depth.yaml`. Keep the calibrations separate and repeat
   calibration if the capture resolution or camera changes.
4. Run depth mode. Press J to print JSON or S to save the observation.

The estimator uses known object height and detected pixel height. It returns
optical-axis depth and approximate distance for supported objects such as
soda cans and cups. The displayed centimetres are Euclidean distance.
Observations remain camera-relative. Compare results at independent measured
distances before relying on them.
Detection can still draw a box when the object is too small for reliable depth.
The configured minimum bounding box height for depth is 30 camera pixels.

## Verify the host capture path

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
./run.sh baxter camera --frames 10
```

The automated tests use a local ROS protocol fixture. The second command
checks a connected Baxter and requires an active head-camera publisher.

A local before-and-after check used four can photos at several image sizes
with synthetic horizontal blur. A hit required a can box overlapping the
labeled box by at least 0.5 IoU. The new profile detected 20 of 36 cans at
40 pixels tall or smaller (up from 2) and 15 of 28 frames with a moving can
(up from 8). It also mislabeled 1 of 12 glass or blank frames (previously 0).
Median CPU inference rose from 39 to 57 ms on the test host. These were
controlled image tests, and live camera recall and latency need a physical run.
Photo sources: [Ossewa](https://commons.wikimedia.org/wiki/File:Coca-Cola_330ml_can.jpg),
[些細な日常](https://commons.wikimedia.org/wiki/File:Coca-cola.jpg),
[UndamagedGOODs](https://commons.wikimedia.org/wiki/File:Can_of_Coca-Cola_Y3000.jpg),
and [Michael Thomas](https://commons.wikimedia.org/wiki/File:Pepsi_Can.jpg).

## Troubleshooting

- **Cannot reach Baxter ROS master**. Check the Ethernet link and the route with
  `ip -4 route get 192.168.0.10`, using the configured IP.
- **No publisher for the image topic**. On the existing Baxter SDK session,
  check `rostopic list` and open the head camera if it is inactive. On a Baxter
  SDK host, the camera tool is `rosrun baxter_tools camera_control.py -o head_camera`.
- **Cannot subscribe**. Verify `BAXTER_HOSTNAME` matches the hostname advertised
  by Baxter and that the laptop can reach the publisher's ROS ports.
- **Calibration required**. Calibrate the profile you're using before running depth.
- **No window or video device**. Use `--frames` for a terminal check, or close
  other apps using the webcam and try another index.

The old Docker archive is retained as a local reference and excluded from Git.
The original distribution instructions are in
[CAMERA_COMPLETE_DEPTH_SENSING_README.md](../../CAMERA_COMPLETE_DEPTH_SENSING_README.md).
