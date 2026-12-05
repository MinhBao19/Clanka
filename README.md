# Baxter Connect + RobotSim + Rerun

Baxter Connect v0.6.1 integrates RobotSim v0.4.0-alpha.2 (MuJoCo), an interactive
Studio dashboard, connection profiles, an integrated ROS emulator, and a Python
bridge for live Rerun visualization and recordings. The optional
[Baxter digital twin](tools/digital_twin/README.md) connects a physical robot
through a configured ROS 1 host and local gateway.

## Prerequisites

The supported baseline is Ubuntu 22.04 or 24.04 on x86-64 with a WebGL browser.
Install Docker Engine (or Docker Desktop) with the Compose and Buildx plugins
using [Docker's installation instructions](https://docs.docker.com/engine/install/ubuntu/).
Docker must be running. The scripts can use sudo if your user lacks Docker access.

Install the host utilities:

```bash
sudo apt update
sudo apt install -y git bash curl gzip python3 python3-venv xdg-utils
```

Verify Docker:

```bash
docker --version
docker compose version
docker buildx version
docker info
```

Internet is needed for the first source build and Rerun package installation.
MuJoCo, simulator Python dependencies and Node.js run inside Docker. Rerun runs
on the host in a separate virtual environment and opens a native GUI. The pinned
Rerun environment requires Python 3.12+, included with Ubuntu 24.04. On Ubuntu
22.04, provide a separate Python 3.12+ interpreter and its venv support, then
use `RERUN_PYTHON=python3.12 ./tools/rerun/install.sh`.

### Local Python with mise

With [mise](https://mise.jdx.dev/getting-started) installed and activated in
your shell, run `mise trust` and `mise install` from the repository root.
The project pins Python 3.14.4 and activates the root `.venv` when you enter
the checkout. It creates the environment if it is missing. In a shell without
activation, use `mise exec -- python` to run the project's Python.
Run `mise reshim` to enable the project's `rerun` wrapper, which sends
recordings to one shared viewer.

## Clone and run Studio

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/MinhBao19/Clanka.git
cd Clanka
git lfs pull --include='RobotSim/**,tools/desktop/**'
./install.sh
```

Git LFS stores the simulator meshes and desktop icon. If you build the vendored
Rerun viewer from source, fetch its assets with `git lfs pull --include='rerun/**'`.

Run commands from the repository root, not `RobotSim/`. Installation creates
`.env` from `.env.example` if missing, builds the application services,
refreshes Studio dependencies from the lockfile, starts the application, and
waits for the simulator and profile gateway. It opens the browser when possible.
The complete simulator assets are included; the original distribution archive
and prebuilt images are not needed for this source-based installation.

| Service | Default address |
|---|---|
| Unified Studio | http://localhost:8081 |
| Simulator API documentation | http://localhost:8001/docs |
| Simulator health | http://localhost:8001/api/v1/health |
| Simulator UDP | 127.0.0.1:5551 |

```bash
./start.sh      # Normal subsequent startup
./status.sh     # Container status
./logs.sh       # Follow logs; Ctrl+C exits the log viewer
./stop.sh       # Stop this project's services, including emulator if running
```

For normal first use, open Studio, select Baxter in the Scene Explorer, and
use the Control or Cartesian tabs. Start/resume the simulation if paused.

## Run Studio and Rerun together

Keep Studio running, then in another terminal at the repository root:

```bash
./tools/rerun/install.sh  # Once; rerun after requirements change
./tools/rerun/run.sh
```

Control Baxter in Studio and inspect its geometry and telemetry in Rerun.
Select `log_time` for live following or `sim_time` for simulation-time playback.
The bridge supplies a large 3D view and grouped
position, velocity, force and control plots. Plot axes have adjustable fixed
ranges so tiny near-zero solver noise is not magnified; raw values are preserved.
The Rerun bridge reads MuJoCo simulation data; the integrated ROS emulator runs separately.

```bash
# Change the API address if you customized its port:
./tools/rerun/run.sh --url http://localhost:8001

# Adjust the display range without rounding recorded data:
./tools/rerun/run.sh --velocity-range 0.01 --force-range 10

# Record instead of launching the live viewer:
mkdir -p recordings
./tools/rerun/run.sh --save recordings/baxter-session.rrd
```

Press Ctrl+C to stop recording, then replay:

```bash
./tools/rerun/.venv/bin/rerun recordings/baxter-session.rrd
```

Restart the bridge after changing the scene. Stop it with Ctrl+C, close
the Viewer, and run `./stop.sh` to finish.
See [bridge details](tools/rerun/README.md).

## Native camera and depth sensing

The [Baxter camera guide](Baxter-Complete-Camera/Baxter-Perception-Portable/README.md)
covers host-only capture, detection, calibration and depth estimation with the
physical Baxter head camera or a webcam.

## Native Rerun and digital twin

To turn a reasoning plan and a tagged scene into Baxter joint trajectories and
an interactive Rerun replay, use the [motion compiler](motion/README.md).
For a browser that runs tabletop commands and edits the simulated scene while
Rerun displays the results, use the [simulation controller](interface/README.md).
The same tabletop controller can preview and execute a reviewed plan on a
calibrated physical Baxter. It uses the ROS agent's drive lease and the
Baxter-Reborn SDK limb driver. Follow the
[tabletop hardware setup](interface/README.md#run-a-tabletop-command-on-baxter).

To use the patched Rerun viewer with simulation, run the following from the
repository root:

```bash
./tools/rerun/install.sh
./start-native.sh
```

The launcher uses the local RobotSim API on port 8001 and passes live telemetry
to the native viewer on port 9877. The first native launch builds the patched
viewer in release mode. See the [native bridge guide](tools/rerun/README.md)
for Rust and system requirements, batched logging, and recording options.

For native Rerun sliders, IK, and viewport drags on a physical Baxter, follow
the [digital twin setup](tools/digital_twin/README.md). It covers the ROS 1
agent, gateway, and `./start-digital-twin.sh`. Follow-only mode mirrors measured
arm positions into the twin.

To apply live RobotSim arm poses to physical Baxter over UDP, use the
[joint command sender and ROS receiver](tools/digital_twin/README.md#stream-robotsim-arm-poses-over-udp).

## Pull and apply updates

Commit or stash your own source changes before pulling. Then:

```bash
git pull --ff-only
./install.sh
./tools/rerun/install.sh  # If using Rerun
```

Stop a running Rerun bridge before updating and restart it afterwards.
`./install.sh` rebuilds changed images, refreshes the existing Studio dependency
volume and recreates changed services. It preserves `.env` and Docker profile
volumes. Recreated simulator containers lose their current simulation state.
A plain `./start.sh` does not rebuild source image dependencies after a pull.

## Configuration

`.env.example` is tracked; `.env` is local and ignored. To customize ports before
first startup:

```bash
cp .env.example .env
# Edit .env, then run ./install.sh or ./start.sh.
```

Keep an existing `.env` when pulling; compare it with `.env.example` for new
settings. Defaults are Studio 8081, API 8001, UDP 5551, and `configs/baxter.yaml`.
All published ports bind to localhost. The Compose project name remains
`baxter-connect-v060` for compatibility with the supplied portable image names.
Use `./scripts/compose.sh` for Compose operations so host-agent overrides and the
project name remain consistent. Two clones using this name share the same
Compose deployment; they are not isolated instances.

## Integrated lightweight ROS emulator

The ROS master, virtual Baxter and feedback bridge start automatically with
`./install.sh` or `./start.sh`. No environment flag or separate startup command
is needed. Compose waits for the ROS master, virtual robot and bridge to become
healthy before starting the gateway and Studio. The launcher also verifies the
emulator status and lab endpoints before reporting that the app is ready.

The first launch downloads `ros:noetic-ros-core`. Open the Emulator panel in
Studio. Feedback should connect at approximately 20 Hz. Motion remains disabled
until you click Arm; targets expire after five seconds. Starting this emulator
does not make it drive the MuJoCo robot.

If the panel reports a name resolution error for `bridge`, check that the
services are healthy:

```bash
./scripts/compose.sh ps -a
./scripts/compose.sh logs --tail=100 master virtual-baxter bridge
./start.sh
```

Transient reconnects show a descriptive message and are retried automatically
by the panel. Deliberately disabling feedback or suppressing messages in the
lab can still produce a disconnected-feedback state; that is part of the lab.
Backend readiness does not depend on the lab publishing feedback.

The optional host networking agent and port-profile tools are described in the
[supplied distribution documentation](docs/Baxter-Connect-distribution-README.md).
Its version heading and older port examples are historical; use the ports above.

## Troubleshooting

```bash
./status.sh
./scripts/compose.sh logs --tail=100 simulator studio web
curl -f http://localhost:8001/api/v1/health
```

If ports are occupied, change `.env`. If Docker reports permission denied,
ensure your Docker service and user access are configured. Re-run `./install.sh`
after dependency changes or if Studio reports missing packages. API clients
must use port 8001, not the old standalone RobotSim port 8000.

## Validation

```bash
python3 -m unittest discover -s tests -v
./scripts/compose.sh config --quiet
./scripts/compose.sh exec -T simulator python -m pytest -q
./scripts/compose.sh exec -T studio npm run build
```

Integration validation previously passed 8 connectivity tests and 931 simulator
tests, plus the Studio build and live endpoints. See
[validation details](docs/INTEGRATION-VALIDATION.md). The root `TEST-RESULTS.txt`
and `UNIFIED-UI-README.md` are historical reports from the supplied release.

## Repository and distribution files

- `RobotSim/`: simulator source, Studio, configs, tests and robot assets.
- `web/`, `networking/`: settings gateway and optional host networking tools.
- `bridge/`, `robot/`: integrated lightweight ROS emulator.
- `tools/rerun/`: maintained Rerun bridge and repo-local launchers.
- `rerun/`: patched source for the native Rerun viewer.
- `tools/digital_twin/`: ROS agent and gateway for the optional physical twin.
- `reasoning/`: [tabletop command planner and simulator](reasoning/README.md).
- `docs/`: preserved upstream instructions and integration reports.

Local environments, node_modules, generated builds, recordings and the
extracted portable folder are ignored. Robot assets and lockfiles are included.
The original RobotSim archives remain tracked for reference (the full archive
is about 46 MB); cloning does not require Git LFS. For a small initial checkout,
use `git clone --depth 1 https://github.com/MinhBao19/Clanka.git`.

When uploading these local changes, include the new application directories
and `.env.example`, not only the README. Inspect `git status`, then commit and
push the source:

```bash
git add .
git diff --cached --stat
git commit -m "Integrate Baxter Connect and repo-local Rerun setup"
git push
```

The clone instructions above assume these changes have been pushed to the
remote's default branch. For a feature branch, clone it with `git clone -b
BRANCH https://github.com/MinhBao19/Clanka.git` instead.

An optional portable installation can use separately obtained release images:

```bash
./install.sh --portable /path/to/extracted/Baxter-Connect-portable-package
```

The package must contain `SHA256SUMS.txt`, `images.txt` and
`docker-images.tar.gz`. This path verifies checksums and loads images before
startup. The Git clone does not include those prebuilt images.

Third-party notices and robot-asset licenses remain in `RobotSim/assets/`.
The original RobotSim instructions are preserved in
[docs/RobotSim-v0.4.0-alpha.2-README.md](docs/RobotSim-v0.4.0-alpha.2-README.md).
