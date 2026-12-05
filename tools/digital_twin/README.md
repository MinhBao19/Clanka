# Baxter two-way arm twin

Target: Rethink Robotics Baxter, ROS 1 SDK over Ethernet, Ubuntu 16.04,
reachable with `ssh ruser@192.168.0.10`.

The gateway routes native Rerun slider, IK, and viewport arm commands to the
ROS agent and mirrors measured arm positions into RobotSim. The
[tabletop controller](../../interface/README.md#run-a-tabletop-command-on-baxter)
uses the same agent directly for reviewed inference commands. Native twin
controls cover all 14 arm joints. The tabletop controller can also use the
electric gripper on its selected arm.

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

If no simulator is already running on port 8001, start the simulator from the
tracked RobotSim checkout using the repository's Compose configuration.

```bash
docker compose up -d --build --wait simulator
curl --fail http://127.0.0.1:8001/api/v1/health
```

Do not run this alongside another instance using the fixed `robotsim-core`
container name. If you already have a healthy simulator on port 8001, reuse it.
The RobotSim and native-source trees are needed on the viewer laptop. Virtual
environments, `target/`, `.env.twin` and recorded data are recreated locally.

Use the [motion compiler](../../motion/README.md) to preview reasoning plans
as simulated joint trajectories and Rerun recordings.

### ROS host

The agent uses ROS's system Python. Use Python 2.7 with Kinetic or Python 3 with
Noetic. It requires `rospy`, `sensor_msgs`, `baxter_core_msgs`, and a ROS
master connected to Baxter. Motion-enabled mode also requires the Baxter SDK's
`baxter_interface` package. The limb adapter draws on Baxter-Reborn's
`BaxterArm` and calls the SDK in position mode. The deployed agent includes
the adapter and owns the drive lease, joint limits, and gripper acknowledgements.

Source your site's ROS and SDK setup, including the Baxter networking
configuration. You can run the agent on your existing SDK computer and tunnel
to that host.

The agent reads joint limits from `/robot_description` and listens to
`/robot/joint_states`, `/robot/state`, and
`/robot/digital_io/{left,right}_lower_cuff/state`. Set `/use_sim_time` to false.
Motion-enabled mode opens both SDK limbs and reads
`/robot/limb/{left,right}/endpoint_state` during SDK initialization.
The selected electric gripper uses the `state`, `properties`, and `command`
topics under `/robot/end_effector/<arm>_gripper/`. Readiness and cuff
feedback are checked even when motors are already enabled.

Create a shared secret once on your viewer computer. Run these commands from
the repository root. Reuse your existing ignored `.env.twin` if present.

```bash
umask 077
test -f .env.twin || python3 -c 'import secrets; print("export BAXTER_TWIN_TOKEN=" + secrets.token_hex(32))' > .env.twin
ssh ruser@192.168.0.10 'mkdir -p ~/clanka-twin'
scp -p tools/digital_twin/{ros_agent,baxter_arm,core,compat,http_util}.py \
  .env.twin ruser@192.168.0.10:clanka-twin/
```

## Run

For inference commands, follow the tabletop controller guide after starting
the SDK agent and SSH tunnel. The remaining steps start the separate native
digital twin and gateway.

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

**Terminal 3 on the viewer computer.** Run the gateway from the repository root.
Keep RobotSim running on port 8001.

```bash
source .env.twin
python3 tools/digital_twin/gateway.py
```

**Terminal 4 on the viewer computer.** Launch the native Rerun twin from the
repository root. Install its Python dependencies with `./tools/rerun/install.sh`
if needed. The launcher rebuilds the modified native viewer.

```bash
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

## Monitor Baxter in the stock Rerun viewer

Start the ROS agent with `python ros_agent.py --follow-only` on the SDK host
and keep the SSH tunnel on local port 8766 open as shown above. From this repo
on the viewer computer, set `BAXTER_TWIN_TOKEN` in the shell to the same secret
used by the agent and use a Python environment with `motion/requirements.txt`
installed. With the stock Rerun viewer listening on port 9877, run:

```bash
python -m tools.digital_twin.rerun_follow
```

Select **Baxter hardware feedback** in Rerun. This recording contains the
measured positions of all 14 arm joints and a 3D pose reconstructed from those
angles. It also displays gripper opening when the agent reports it. The head
and any gripper without feedback use their model defaults. This works alongside
the simulator recording on Windows and Linux. The bridge reads the agent's
state over the SSH tunnel and works without RobotSim or the twin gateway.
Use `python -m tools.digital_twin.rerun_follow --layout` to make the feedback
dashboard the default layout for `clanka`. The regular launch uses the
existing viewer layout.

## JSON contract

Agent endpoints use `Authorization: Bearer $BAXTER_TWIN_TOKEN`:

- `GET /state`: `instance`, `sequence`, `positions` (14 joint-name/radian pairs),
  `limits` (joint-name to `[lower, upper]`), `feedback_age`, `ready`,
  `allow_motion`, `session`, `fault`.
- `POST /arm` with `{}` returns a fresh `session` after readiness checks.
- `POST /command` with `session` and `positions` validates and refreshes the
  250 ms command lease.
- `POST /stop` with `{}` invalidates the session and pending targets.

The [tabletop controller](../../interface/README.md#run-a-tabletop-command-on-baxter)
uses an exclusive, single-arm lease. Start the ROS agent with
`--electric-gripper left` or `--electric-gripper right` to expose that arm's
electric gripper feedback. Its `/arm` request supplies `arm`, agent `instance`,
and all measured `positions` from the preview as a start-pose precondition.
Its `/command` requests contain positions for that arm only, and may include
`gripper_open` (`0` or `1`). Gripper commands return an acknowledgement ID to
match against the feedback in `/state`. End the lease with `POST /stop` and
its `session`. The same 250 ms watchdog covers the arm and gripper.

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
[SDK limb implementation](https://github.com/RethinkRobotics/baxter_interface/blob/master/src/baxter_interface/limb.py),
and [electric gripper command and feedback](https://github.com/RethinkRobotics/baxter_interface/blob/master/src/baxter_interface/gripper.py).
