# Baxter two-way arm twin

Target: Rethink Robotics Baxter, ROS 1 SDK over Ethernet, Ubuntu 16.04,
reachable with `ssh ruser@192.168.0.10`.

The ROS agent translates Baxter's ROS messages to JSON. The gateway routes
native Rerun slider/IK/viewport arm commands to the agent, and measured arm
positions back into RobotSim. Physical feedback is never echoed as a physical
command. All 14 arm joints are supported; head and grippers are not mapped.

Motors are assumed already enabled. The agent permits commands by default and
the gateway enters **drive** after its initial healthy connection. No movement
is requested until a digital arm edit arrives. It never enables motors, clears
faults or releases an emergency stop. Use `--follow-only` on both processes for
observation/hand-guidance only.

## Prepare

### New viewer laptop

Use Ubuntu 24.04 (or another system with Python 3.12+, a supported desktop GPU
driver and Docker Compose V2). Ubuntu 16.04 is the robot/ROS host; it is not the
recommended viewer laptop OS. Clone this branch and run the following from the
repository root. Rust is needed to build the patched native viewer, not on Baxter.

```bash
sudo apt update
sudo apt install -y build-essential pkg-config libudev-dev libxkbcommon-dev libssl-dev python3-venv curl openssh-client
# Skip the Rust installer if cargo is already available.
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
./tools/rerun/install.sh
```

Docker Engine and Compose V2 must already be installed and usable by your user:

```bash
docker --version
docker compose version
```

This branch ships RobotSim as an archive, not as an unpacked backend checkout.
If no simulator is already running on port 8001, extract the tracked full
distribution and start its simulator only. Its default port is 8000, so the
explicit port override below is required. This avoids relying on the ignored
portable folder or leftovers on the development laptop.

```bash
sha256sum -c RobotSim_v0.4.0-alpha.2_checksums.txt
mkdir -p "$HOME/.cache/clanka-twin-backend"
tar -xzf RobotSim_v0.4.0-alpha.2_full.tar.gz -C "$HOME/.cache/clanka-twin-backend"
ROBOTSIM_API_PORT=8001 ROBOTSIM_UDP_HOST_PORT=5551 docker compose --project-directory "$HOME/.cache/clanka-twin-backend/RobotSim" up -d --build --wait simulator
curl --fail http://127.0.0.1:8001/api/v1/health
```

Do not run this alongside another instance using the fixed `robotsim-core`
container name. If you already have a healthy simulator on port 8001, reuse it.
The archive and native-source tree are needed on the viewer laptop; virtual
environments, `target/`, `.env.twin` and recorded data are recreated locally.

### ROS host

The agent uses ROS's system Python: Python 2.7 on Kinetic or Python 3 on Noetic.
It requires `rospy`, `sensor_msgs`, `baxter_core_msgs` and a ROS master connected
to the actual robot. It does not require pip packages, `baxter_interface` or
Rerun. Source your site's ROS/SDK setup and Baxter networking configuration;
do not point it at the lightweight emulator. Ubuntu version alone does not
establish that ROS is installed on the SSH host. If needed, run the agent on
your existing SDK computer and tunnel that host instead.

Required topics/parameters: `/robot_description` limits for every arm joint,
`/robot/joint_states`, `/robot/state`, and
`/robot/digital_io/{left,right}_lower_cuff/state`. `/use_sim_time` must be false.
Readiness and cuff feedback are checked even when motors are already enabled.

Create a shared secret once on your viewer computer. `.env.twin` is ignored:

```bash
cd ~/phys_ai_hackathon
umask 077
python3 -c 'import secrets; print("export BAXTER_TWIN_TOKEN=" + secrets.token_hex(32))' > .env.twin
ssh ruser@192.168.0.10 'mkdir -p ~/clanka-twin'
scp tools/digital_twin/ros_agent.py tools/digital_twin/core.py tools/digital_twin/compat.py tools/digital_twin/http_util.py .env.twin ruser@192.168.0.10:clanka-twin/
```

## Run

**Terminal 1: robot/SDK host.** Source your existing Baxter SDK environment.
The Kinetic setup below only loads base ROS; your workspace may also require
its own `setup.bash` and ROS networking configuration.

```bash
ssh ruser@192.168.0.10
source /opt/ros/kinetic/setup.bash
cd ~/clanka-twin
source .env.twin
python ros_agent.py
```

**Terminal 2: viewer computer, SSH tunnel.** The agent binds only to loopback.

```bash
ssh -N -L 8766:127.0.0.1:8766 ruser@192.168.0.10
```

**Terminal 3: viewer computer, gateway.** Keep RobotSim running on port 8001.

```bash
cd ~/phys_ai_hackathon
source .env.twin
python3 tools/digital_twin/gateway.py
```

**Terminal 4: viewer computer, Rerun.** Install Python dependencies once with
`./tools/rerun/install.sh` if needed. Launch rebuilds the modified native viewer.

```bash
cd ~/phys_ai_hackathon
source .env.twin
curl --fail http://127.0.0.1:8002/twin/status
./start-digital-twin.sh
```

Wait for `fresh: true`, `error: null` and increasing `mirrored_samples` in status.
Select **Joints**, choose an arm and enable live sliders. Begin with small edits.
IK solutions and viewport drags pass through the same checked joint route.
Clear the workspace and maintain access to the physical emergency stop before
controlling hardware; enabled motors do not establish collision-free motion.

## Hand guidance and stopping

**drive** accepts digital arm edits while measured positions supply feedback.
**follow** rejects digital motion and follows physical arm movement.

In a local terminal with `.env.twin` sourced:

```bash
python3 tools/digital_twin/gateway.py --mode follow
# Use Baxter's normal cuff/hand-guidance procedure.
# After releasing the cuff, resume digital command acceptance:
python3 tools/digital_twin/gateway.py --mode drive
```

Pressing a cuff also cancels drive. The native **Hold** command disarms.
An edit expires two seconds after the last digital command, returning to follow;
select drive again for another session. A later connection failure never
replays targets or automatically resumes drive. An agent restart requires
restarting the gateway. For a motion-free startup, use `--follow-only` on both
processes; restart both without that flag to permit physical commands.

Ctrl+C stops each process. Closing Rerun alone does not stop the separately
running gateway: a pending edit can run until its two-second lease expires.
A lost gateway/SSH connection expires the agent command lease within 250 ms.
Software disarming does not replace the physical emergency stop. Stop other
ROS command publishers, old viewers and Studio sessions before using the twin;
direct simulator access bypasses the gateway.

## Limits and fidelity

Targets are checked against actual URDF joint limits. An edit more than 0.25 rad
from a measured joint angle is rejected. Published targets advance at most
0.2 rad/s without catch-up bursts. Tracking error over 0.2 rad, stale joint,
assembly or cuff feedback (300 ms), robot disablement or faults cancel drive.
These guards do not provide a collision planner or certified safety controller.

The gateway mirrors positions at up to 20 Hz. Native arm position telemetry is
measured; other fields (velocities, forces, contacts and body poses) remain
simulated. RobotSim's public API applies actuator position targets through
physics rather than overriding the pose instantly. Its 3D model can lag or
differ under gravity/contacts. This is not calibrated force reflection or exact
pose injection. Age uses local monotonic arrival times rather than synchronized
source clocks.

Both services bind to loopback. Agent/control requests require the shared
secret; native viewer commands use the trusted local gateway. ROS networking
between the agent and Baxter uses the existing SDK configuration.

## JSON contract

Agent endpoints use `Authorization: Bearer $BAXTER_TWIN_TOKEN`:

- `GET /state`: `instance`, `sequence`, `positions` (14 joint-name/radian pairs),
  `limits` (joint-name to `[lower, upper]`), `feedback_age`, `ready`,
  `allow_motion`, `session`, `fault`.
- `POST /arm` with `{}` returns a fresh `session` after readiness checks.
- `POST /command` with `session` and `positions` validates and refreshes the
  250 ms command lease.
- `POST /stop` with `{}` invalidates the session and pending targets.

Gateway routes: `GET /twin/status`, authenticated `POST /twin/mode` with
`{"mode":"follow"}` or `{"mode":"drive"}`, RobotSim `/api/v1/` read routes,
and `/api/v1/robots/baxter/joints` for digital arm edits. Gripper, reset,
actuator and other mutations are blocked. An existing Ethernet JSON service
must implement this contract or needs an adapter. Baxter's stock ROS SDK
itself is not an HTTP JSON service.

## Validation

```bash
python3 -m unittest discover -s tools/digital_twin -v
tools/rerun/.venv/bin/python -m unittest discover -s tools/rerun -p test_streaming.py -v
```

Before physical testing on the second laptop, first run both services with
`--follow-only` and confirm measured arm motion appears in the viewer. Then
restart in the normal drive configuration, make a single small joint edit and
compare measured angle and physical direction. Check Hold, cuff cancellation
and a tunnel disconnect before attempting IK or viewport dragging. Confirm
fault recovery requires a new drive selection and never replays the old edit.
These are hardware acceptance checks, not results established by unit tests.

No physical Baxter or ROS Kinetic runtime was connected during development.
Mocked tests cover routing, guards and connection failures. Python 2.7 support
is implemented for the agent but must be exercised on your SDK computer.
Hardware commissioning, ROS networking and topic-rate checks remain.

Protocol references: [official JointCommand](https://github.com/RethinkRobotics/baxter_common/blob/master/baxter_core_msgs/msg/JointCommand.msg),
[assembly state](https://github.com/RethinkRobotics/baxter_common/blob/master/baxter_core_msgs/msg/AssemblyState.msg),
and [SDK limb implementation](https://github.com/RethinkRobotics/baxter_interface/blob/master/src/baxter_interface/limb.py).
