# RobotSim

For two-way physical Baxter arm synchronization, see the
[digital twin guide](tools/digital_twin/README.md). It adds a ROS 1 hardware agent,
a local gateway, and `./start-digital-twin.sh`. Drive mode becomes available on
the initial healthy connection; `--follow-only` disables digital motion.
ROS/network configuration and hardware commissioning are required.

## Native Rerun latency patch (this branch)

```bash
./tools/rerun/install.sh
./start-native.sh
```

Keep RobotSim running on `http://127.0.0.1:8001`. If its Compose project is in
another checkout, set `BAXTER_PROJECT_DIR` to that checkout before launching.
This branch contains the native Rerun source fork; the older Docker instructions
below describe the standalone backend. The first native launch builds the patched
viewer in release mode and needs Rust 1.98.1 and the Linux build dependencies in
`rerun/BUILD.md`. The Python bridge needs Python 3.12+.

The patch adds independent 30 Hz pose / 10 Hz telemetry reads, latest-sample
queues, grouped scalar logging, a 10-second plot window, bounded live history,
faster native controls and automatic Follow-live selection when live arm controls
are enabled. Scalar precision is retained. `send_columns` is implemented as an
option; small column batches benchmarked worse, so grouped live rows are default.

See [the bridge guide](tools/rerun/README.md) for measurements, validation commands,
column-mode options and use with a separate native-source checkout. Rebuild the
viewer to apply the Rust fixes; restarting only Python does not update native controls.

**Version:** v0.4.0-alpha.2  
**Status:** Alpha — Active Development  
**Physics Engine:** MuJoCo  
**Deployment:** Docker Compose  
**Default Robot:** Baxter

## 1. Overview

RobotSim is a standalone robotics simulation platform designed for developing, testing and evaluating robotic controllers, motion planning algorithms and AI-driven robotic systems.

The platform provides a real-time physics simulation, an interactive web-based interface and communication interfaces for external controllers.

Although the platform currently focuses on Baxter, its architecture is designed to support multiple robot models and configurations.

RobotSim operates independently of ROS and does not require access to a physical robot.

## 2. Features

- Real-time MuJoCo physics simulation.
- Interactive 3D web-based simulation interface.
- Baxter dual-arm robot with 14 arm joints, head rotation and functional mechanical grippers.
- Joint position control and state monitoring.
- Forward and inverse kinematics.
- Jacobian computation.
- Cartesian end-effector control.
- Configurable simulation environments.
- REST, WebSocket and UDP communication.
- Python SDK for external controller development.
- Controller ownership and heartbeat management.
- Fixed-step and real-time simulation modes.
- Telemetry recording.
- Automatic Docker service startup.
- Automatic browser launch.
- Automated regression testing.

## 3. System Requirements

### Required software

- Docker Engine or Docker Desktop.
- Docker Compose V2.
- Modern web browser.
- Bash.
- curl.
- xdg-open for automatic browser launch on Linux.

Ubuntu 24.04 LTS is the primary development environment.

Python, Node.js, MuJoCo and other application dependencies are managed through Docker and do not need to be installed separately for normal operation.

### Recommended hardware

| Component | Recommendation |
|---|---|
| CPU | Modern 4-core processor or better |
| RAM | 16 GB or more |
| GPU | Hardware-accelerated graphics recommended |
| Storage | At least 10 GB available |
| Network | Internet connection for initial installation |

A dedicated NVIDIA GPU is not mandatory for basic simulation and browser-based rendering.

## 4. Installation

Obtain the complete RobotSim distribution archive:

```text
RobotSim_v0.4.0-alpha.2_full.tar.gz
```

Extract the archive:

```bash
mkdir -p ~/ros_stuff

tar -xzf RobotSim_v0.4.0-alpha.2_full.tar.gz \
    -C ~/ros_stuff

cd ~/ros_stuff/RobotSim
```

Ensure the launcher scripts are executable:

```bash
chmod +x start.sh stop.sh
```

Verify Docker availability:

```bash
docker --version
docker compose version
```

Build the Docker images:

```bash
docker compose build
```

The initial build requires an internet connection and may take several minutes.

## 5. Starting RobotSim

From the project directory, execute:

```bash
./start.sh
```

The launcher automatically:

1. Starts the simulator container.
2. Starts the RobotSim API server.
3. Loads the Baxter simulation configuration.
4. Waits for the simulation API to become available.
5. Starts and checks RobotSim Studio.
6. Opens RobotSim Studio in the default web browser.

If the browser does not open automatically, navigate to:

```text
http://localhost:8080
```

Alternatively, start the containers without opening the browser:

```bash
docker compose up -d
```

## 6. Stopping RobotSim

Stop all RobotSim services:

```bash
./stop.sh
```

Alternatively:

```bash
docker compose stop
```

To stop and remove the containers:

```bash
docker compose down
```

Stopping or removing the containers does not delete the project source code or robot assets.

## 7. Service Architecture

```text
RobotSim
│
├── Simulator Container
│   ├── MuJoCo Physics Engine
│   ├── Simulation Engine
│   ├── Robot Models
│   ├── Kinematics
│   ├── Controller Management
│   └── Communication API
│
├── Studio Container
│   ├── React
│   ├── TypeScript
│   ├── Three.js
│   └── Interactive Robot Interface
│
└── External Applications
    ├── Python SDK
    ├── Custom Controllers
    ├── AI Agents
    └── Research Applications
```

### Network services

| Service | Protocol | Default port |
|---|---|---:|
| RobotSim Studio | HTTP | 8080 |
| Simulation API | HTTP | 8000 |
| Real-time communication | WebSocket | 8000 |
| External controller communication | UDP | 5550 |

### Local service addresses

| Service | Address |
|---|---|
| Studio | `http://localhost:8080` |
| API | `http://localhost:8000` |
| Interactive API documentation | `http://localhost:8000/docs` |
| API health check | `http://localhost:8000/api/v1/health` |

Services are bound to the local host by default.

## 8. Using RobotSim Studio

RobotSim Studio provides an interactive environment for operating and inspecting the simulated robot.

Available functionality includes:

- Orbiting, panning and zooming the simulation camera.
- Starting, pausing and resetting the simulation.
- Adjusting simulation speed.
- Controlling individual robot joints.
- Monitoring joint positions, velocities and actuator forces.
- Inspecting robot metadata.
- Cartesian target manipulation.
- Forward and inverse kinematics.
- Opening and closing Baxter's grippers.
- Managing external controller sessions.
- Recording simulation telemetry.
- Managing workspace configurations.

Some functionality remains under active development.

## 9. Robot Configurations

The default configuration is:

```text
configs/baxter.yaml
```

To launch a different simulation configuration:

```bash
ROBOTSIM_CONFIG=configs/multi_robot.yaml ./start.sh
```

To return to Baxter:

```bash
./start.sh
```

Additional robot models and environments can be configured through YAML files and MuJoCo XML assets.

## 10. External Controller Development

RobotSim supports external applications through its communication API and Python SDK.

External applications can access robot capabilities, retrieve simulation states, submit control commands and perform kinematic calculations.

### Check API availability

```bash
curl http://localhost:8000/api/v1/health
```

### Retrieve Baxter information

```bash
curl http://localhost:8000/api/v1/robots/baxter
```

### Retrieve Baxter state

```bash
curl http://localhost:8000/api/v1/robots/baxter/state
```

### Retrieve semantic robot capabilities

```bash
curl http://localhost:8000/api/v1/robots/baxter/interface
```

### Retrieve left-arm state

```bash
curl \
    http://localhost:8000/api/v1/robots/baxter/interface/groups/left_arm/state
```

### Interactive API documentation

The FastAPI documentation provides the available endpoints, request schemas and response formats.

```text
http://localhost:8000/docs
```

### Python SDK

The SDK source is located at:

```text
src/robotsim/sdk/
```

External controller examples are located at:

```text
examples/external_controllers/
```

External controllers should use the controller ownership and heartbeat mechanisms to avoid conflicting commands.

## 11. Project Structure

```text
RobotSim/
├── assets/
│   ├── robots/
│   ├── objects/
│   └── environments/
├── benchmarks/
├── configs/
│   └── robot_profiles/
├── controllers/
├── docker/
├── docs/
├── examples/
│   └── external_controllers/
├── experiments/
├── recordings/
├── scenes/
├── scripts/
├── src/
│   └── robotsim/
│       ├── api/
│       ├── communication/
│       ├── configuration/
│       ├── core/
│       ├── diagnostics/
│       ├── entities/
│       ├── physics/
│       ├── rendering/
│       ├── robots/
│       ├── scenes/
│       └── sdk/
├── studio/
├── tests/
├── compose.yaml
├── pyproject.toml
├── start.sh
├── stop.sh
└── README.md
```

## 12. Docker Management

Run the following commands from the RobotSim project directory.

| Operation | Command |
|---|---|
| Start RobotSim | `./start.sh` |
| Stop RobotSim | `./stop.sh` |
| Start containers | `docker compose up -d` |
| Stop containers | `docker compose stop` |
| Container status | `docker compose ps` |
| View logs | `docker compose logs -f` |
| Restart simulator | `docker compose restart simulator` |
| Restart Studio | `docker compose restart studio` |
| Rebuild images | `docker compose build` |
| Rebuild and restart | `docker compose up -d --build` |
| Remove containers | `docker compose down` |
| Simulator terminal | `docker compose exec simulator bash` |
| Studio terminal | `docker compose exec studio sh` |

## 13. Development and Testing

### Python regression tests

```bash
docker compose exec -T simulator \
    python -m pytest -q
```

### Python compilation check

```bash
docker compose exec -T simulator \
    python -m compileall -q src/robotsim
```

### Frontend compilation

```bash
docker compose exec -T studio npm run build
```

### Validate Docker configuration

```bash
docker compose config --quiet
```

### Latest validation results

| Test | Result |
|---|---|
| Python regression suite | 931 passed |
| Python regression warnings | 1 |
| TypeScript compilation | Passed |
| Vite production build | Passed |
| npm security audit | 0 vulnerabilities reported |

These results represent the validated Baxter integration baseline before the startup automation update.

## 14. Troubleshooting

### Docker is unavailable

Check the Docker service:

```bash
sudo systemctl status docker
```

Start Docker if necessary:

```bash
sudo systemctl start docker
```

### Studio does not open automatically

Open the following address manually:

```text
http://localhost:8080
```

Check container status:

```bash
docker compose ps
```

### API server is unavailable

Inspect simulator logs:

```bash
docker compose logs --tail=100 simulator
```

Restart the simulator:

```bash
docker compose restart simulator
```

### Studio cannot connect to the simulator

Check API availability:

```bash
curl http://localhost:8000/api/v1/health
```

Inspect Studio logs:

```bash
docker compose logs --tail=100 studio
```

### Frontend dependencies are missing

Install the dependencies inside the Studio container:

```bash
docker compose exec -T studio npm ci
```

Restart Studio:

```bash
docker compose restart studio
```

### Permission denied when installing frontend dependencies on the host

Stop Studio:

```bash
docker compose stop studio
```

Restore ownership of the host Studio directory:

```bash
sudo chown -R "$(id -u):$(id -g)" studio
```

Reinstall the frontend dependencies:

```bash
cd studio
rm -rf node_modules
npm ci
npm run build
cd ..
```

Do not delete `package-lock.json` or install npm dependencies using sudo.

### Port already in use

Inspect occupied ports:

```bash
ss -ltnp | grep -E ':8000|:8080'
ss -lunp | grep ':5550'
```

Identify the conflicting application before stopping it or changing the RobotSim port configuration.

### Rebuild the environment

```bash
docker compose down
docker compose build
./start.sh
```

Avoid deleting Docker volumes unless necessary, as this may remove persistent container data.

## 15. Current Development Status

RobotSim is currently an alpha-stage research and development platform.

### Implemented

- Simulation engine.
- MuJoCo physics integration.
- Multi-robot scene support.
- Interactive web interface.
- Joint control and monitoring.
- Forward kinematics.
- Jacobian computation.
- Inverse kinematics.
- External controller communication.
- Semantic robot abstraction.
- Baxter robot integration.
- Reconstructed Baxter visual meshes.
- Functional mechanical grippers.
- Automated service startup configuration.

### Under development

- Physical grasping validation.
- Manipulation environments.
- Object management.
- Contact and force visualisation.
- Simulated RGB and depth cameras.
- Collision-aware motion planning.
- Advanced dynamics controllers.
- Coordinated dual-arm manipulation.
- Learning-based controllers.
- AI-driven autonomous task execution.

## 16. Safety and Limitations

RobotSim is intended for simulation, research and controller development.

Successful execution in simulation does not guarantee safe or equivalent execution on a physical robot.

The Baxter model currently uses approximate actuator parameters, gravity compensation, simplified collision geometry and provisional gripper dynamics.

Physical grasping reliability, comprehensive self-collision safety and hardware-equivalent dynamics have not yet been fully validated.

External communication interfaces are intended for trusted local development environments. Do not expose the API or controller ports directly to untrusted networks.

Controllers developed using RobotSim must undergo independent hardware safety validation before deployment on a physical robot.

## 17. Distribution

RobotSim is distributed in two archive formats.

| Archive | Purpose |
|---|---|
| `RobotSim_v0.4.0-alpha.2_full.tar.gz` | Complete runnable project, including robot assets |
| `RobotSim_v0.4.0-alpha.2_source.tar.gz` | Lightweight source archive for software development and architecture review |
| `RobotSim_v0.4.0-alpha.2_checksums.txt` | Distribution integrity verification |

Verify archive integrity:

```bash
sha256sum -c RobotSim_v0.4.0-alpha.2_checksums.txt
```

The source-only archive does not include the robot assets required for a complete simulation.

The full distribution contains the project source and assets but does not include prebuilt Docker images. Internet access is therefore required for the initial Docker build.

## 18. Related Projects

RobotSim is designed to operate independently of other robotic software projects.

- **RobotSim:** Physics simulation and virtual robot development.
- **BaxterInterface:** External control, perception, reasoning and AI integration.
- **Baxter-Reborn:** Physical Baxter hardware infrastructure and existing research controllers.

Communication between these projects should occur through defined interfaces rather than direct dependencies on simulator internals.

## 19. Third-Party Software

RobotSim incorporates third-party software and robot description assets, including MuJoCo, React, Three.js, FastAPI and Baxter robot descriptions.

Third-party components remain subject to their respective licences. Original copyright and licence notices should be retained when redistributing the project.

---

**RobotSim — Robotics Simulation and Controller Development Platform**
