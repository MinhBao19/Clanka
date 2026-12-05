# Baxter Camera — Complete Depth Sensing

## Overview

This distribution combines the physical Baxter head-camera gateway with the Clanka perception module. A single launcher manages the ROS Kinetic camera container, RTSP streaming and the modern Python perception application. Webcam mode allows development without a robot. No robot motion commands are launched.

## 1. Prepare the distribution (sender only)

The supplied `Baxter-Perception-Portable.zip` contains the perception source, installer, launcher and camera profiles, but **not** the Docker image. Add the previously exported image before sharing:

```bash
cd ~/Downloads
unzip Baxter-Perception-Portable.zip
cp ~/baxter-camera-docker/baxter-camera-v1.0.tar.gz Baxter-Perception-Portable/
cp CAMERA_COMPLETE_DEPTH_SENSING_README.md Baxter-Perception-Portable/
zip -0 -r Baxter-Complete.zip Baxter-Perception-Portable -x '*/.venv/*' '*/__pycache__/*' '*/recordings/*'
```

Place this README in Downloads before running the commands. Review the Docker image and any recordings or calibration files for private information before distribution. If the image has not been exported, on the original machine with the configured camera container run:

```bash
docker commit baxter-camera baxter-camera-gateway:1.0
docker save baxter-camera-gateway:1.0 | gzip -1 > ~/baxter-camera-docker/baxter-camera-v1.0.tar.gz
```

The image must contain `/home/ros/rtsp-server/start_camera.sh`, `camera_rtsp.py`, MediaMTX and FFmpeg. Do not extract the Docker tarball manually.

## 2. Requirements (recipient)

- Native x86-64 Linux (Ubuntu recommended), graphical desktop and sufficient disk space for Docker, Python and model weights.
- Python 3.12 with venv support, or Python 3.13. The original project declares Python >=3.13; the launcher uses 3.12 as a compatibility workaround.
- Internet access for initial Python dependencies and model downloads.
- Docker for physical Baxter mode; a webcam for offline robot development.
- NVIDIA GPU optional; the detector automatically selects CUDA if PyTorch reports it available, otherwise CPU. No host ROS installation is needed.

On Ubuntu:

```bash
sudo apt update
sudo apt install git ffmpeg libgl1 libglib2.0-0 unzip iproute2
```

Install Python and its matching venv package using a trusted source appropriate for your Ubuntu version. Verify `python3.12 --version` or `python3.13 --version`. Ubuntu 22.04 does not ship Python 3.12 as its default interpreter.

For Baxter mode, if Docker is not already installed:

```bash
sudo apt install docker.io
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
```

Log out and back in, then verify `docker version`. Docker group membership grants effectively root-level privileges.

## 3. Install once

```bash
unzip Baxter-Complete.zip
cd Baxter-Perception-Portable
bash install.sh
```

For Python 3.13 instead:

```bash
PYTHON=python3.13 bash install.sh
```

The installer creates `.venv`, installs requirements, checks dependencies and imports the Docker image if the tarball is present. If the tarball is present, Docker must be usable even when you intend to test webcam mode. Do not copy a virtual environment from another machine.

## 4. Test without Baxter

```bash
bash run.sh webcam camera
bash run.sh webcam detect
```

Run one command at a time; close the previous window before starting the next. The default webcam index is 0; change `profiles/webcam/camera.yaml` if needed.

## 5. Connect to the physical Baxter

Connect Ethernet to the robot network and power the robot according to laboratory procedures. Defaults:

| Parameter | Value |
|---|---|
| Robot IP | 192.168.0.10 |
| Robot hostname | 011403P0006 |
| ROS master port | 11311 |
| Head camera topic | /cameras/head_camera/image |
| RTSP stream | rtsp://127.0.0.1:8554/baxter |
| Expected video | 640 × 400, 25 FPS |

```bash
ip -4 route get 192.168.0.10
ping -c 4 192.168.0.10
```

Configure an approved unused host IP on the robot subnet if necessary. The launcher discovers the host source IP from the routing table; it does not configure Ethernet or discover the robot's IP automatically. Stop old camera publishers before launching.

```bash
bash run.sh baxter camera
```

For another robot, replace the example values with its actual IP and ROS hostname:

```bash
BAXTER_IP=192.168.0.20 BAXTER_HOSTNAME=ROBOT_HOSTNAME bash run.sh baxter detect
```

The launcher checks TCP port 11311, starts a dedicated host-networked container, waits up to 30 seconds for RTSP and removes its own container on normal exit or handled interruption. No separate ROS, FFmpeg or MediaMTX terminal is needed.

## 6. Commands

| Task | Physical Baxter | Webcam |
|---|---|---|
| Preview | `bash run.sh baxter camera` | `bash run.sh webcam camera` |
| Object detection | `bash run.sh baxter detect` | `bash run.sh webcam detect` |
| Calibration at 1.1 m | `bash run.sh baxter calibrate 1.1` | `bash run.sh webcam calibrate 1.1` |
| Live depth | `bash run.sh baxter depth` | `bash run.sh webcam depth` |

## 7. Calibrate depth sensing

Measure the actual full height of an upright soda can. The default is 0.137 m; edit `profiles/baxter/objects.yaml` (or the webcam equivalent) if different. Place the entire can near the image centre at a measured optical-axis depth of 1.10 m from the camera. Avoid occlusion, tilted cans and cropped bounding boxes.

```bash
bash run.sh baxter calibrate 1.1
```

Press Space to collect 20 valid detections. The median detected pixel height is used to calculate focal length. The calibration is saved to `profiles/baxter/depth.yaml`; insufficient samples are not saved. Press Q or Esc to exit. For a 50 cm calibration, substitute `0.5`. Calibrate each camera separately; never reuse webcam calibration for Baxter. The supplied profiles start uncalibrated. The previously captured cropped can image is not required by this live calibration tool.

## 8. Real-time depth estimation

```bash
bash run.sh baxter depth
```

The application detects supported objects (soda can and paper cup), estimates their depth and displays distance in centimetres. Press J to print JSON, S to save a recording and Q/Esc to exit.

The geometric model uses `f = Z_ref * h_ref / H` and `Z = f * H / h`, where H is known physical height in metres, h is bounding-box height in pixels, and f is calibrated focal length in pixels. Camera-relative coordinates use X right, Y down and Z forward; displayed distance is the Euclidean distance, not necessarily optical-axis depth. The JSON position validity flag remains false; robot-base transforms and motion validation are not implemented.

Default accepted depth is 0.15–2.0 m with a minimum 30-pixel bounding-box height. Actual usable range depends on object size, calibration and detection quality. Validate against independent measured distances (e.g. 0.5, 1.0 and 1.5 m). This is known-object geometric estimation, not a dense depth map or a physical depth sensor.

## 9. Troubleshooting

| Symptom | Action |
|---|---|
| Baxter unavailable | Use `bash run.sh webcam detect`; physical RTSP cannot operate without a camera source. |
| Cannot open RTSP | Check robot connectivity, hostname, camera availability and old publishers on port 8554. |
| Existing container | Inspect `docker logs baxter-perception-camera`; if confirmed stale, remove with `docker rm -f baxter-perception-camera`. |
| Calibration required | Run calibration for the selected camera before depth mode. |
| YAML error | Check the relevant profile for indentation and missing colons. |
| No CUDA | Check NVIDIA driver and PyTorch CUDA support; CPU detection is available. |
| Webcam unavailable | Close other camera applications and check the configured camera index. |

To inspect a running stream from another terminal when troubleshooting only:

```bash
docker logs --tail 50 baxter-perception-camera
ss -ltnp | grep ':8554'
ffprobe -v error -rtsp_transport tcp rtsp://127.0.0.1:8554/baxter
```

The launcher normally removes its container on exit, so logs may no longer be available after failure. It prints recent logs when RTSP readiness times out.

## 10. Package structure and limitations

`install.sh` installs dependencies; `run.sh` selects camera and task; `profiles/` holds independent camera, detector, object and depth settings; `src/` and `tools/` contain Clanka perception; `UPSTREAM_README.md` retains upstream documentation. The main Baxter control container and RobotSim are not included.

The camera image was previously observed running MediaMTX and FFmpeg on the original machine. The portable package has not been end-to-end validated on a recipient machine or against a live robot. Dependency compatibility, GPU acceleration, camera availability, latency and calibration accuracy require testing. Capture is synchronous and may accumulate latency; automatic reconnection is not implemented. RTSP may be exposed to the local network depending on the MediaMTX configuration; use an isolated trusted network. Do not use these approximate estimates to command autonomous robot motion without independent safety and accuracy validation.
