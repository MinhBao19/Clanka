# Baxter tabletop controller

Run from the repository root with the motion dependencies installed.

```bash
python -m pip install -r motion/requirements.txt
python -m interface
```

On a Linux desktop with X11 or XWayland, the controller opens in a compact,
borderless Firefox window. Pick Offline, JEV, or ChatGPT, then enter a tabletop
command. The controller runs the existing planner and Baxter motion compiler.
Edits and completed commands update the session scene, and each new command
starts from the previous simulated arm pose.
The controller plays simulation-only commands at 2× speed in a background worker. You can
close the browser while a command runs. Scene edits are available between runs.
Use **Stop backend** to shut down the controller backend, simulator and telemetry.
The panel stays available for **Start backend**, which loads the configured scene,
homes both arms, and begins a new recording. Any active command ends at Stop.
Previously written `.rrd` files are available in the recording output directory.
Commands that are unsupported, ambiguous, already satisfied, or fail motion
checks open a **Command cannot run** warning. No command playback starts and
the scene and arm pose are retained. An occupied support/container must have
its contents moved first. Fix the command or scene and submit it again.

Use `--no-window` to serve [the controller](http://127.0.0.1:8775/) without
opening Firefox. The desktop panel uses `xprop` from `x11-utils`. Set
`CLANKA_FIREFOX` to use a specific Firefox executable.
Drag the strip at the top to move the window.

To build smaller JavaScript and CSS assets, run from the repository root.

```bash
npm ci --prefix RobotSim/studio
node interface/minify.mjs
```

The controller serves generated assets from `interface/build/` when their
timestamps are at least as recent as the source files. Re-run the minifier
after editing JavaScript or CSS to serve the new build.

Run `python tools/desktop/install.py` to register the Ubuntu app entries for
Clanka Controller and Rerun. Use `--port` if the controller uses a custom port.

Add an object by entering its ID, tag, and pose. Select an existing object to
move or delete it. Leave Z blank to seat an object on the table, or enter Z
to set its height explicitly. **Shuffle** gives each existing object a new,
upright position without overlap and clears its placement and pour state.
Position uses metres in the displayed scene frame. Roll, pitch, and yaw use
degrees. JEV and ChatGPT are available when their API keys are configured.
See the [decision model setup](../reasoning/README.md).

Try `Move the glass 2 cm left` or `Move the glass 3 cm up, then move the glass
3 cm down`. The planner emits a `move_relative` action for each displacement.
`Slightly` defaults to 5 cm. The simulated arm reaches for the object,
closes its gripper, carries the object with IK, and releases it at the requested
pose. Rerun shows the gripper and object paths. A move below the tabletop
returns an error and leaves the scene at its starting pose.

For a captured gesture, try `Reach toward the glass, then tilt left` or
`Press right on the coffee coaster`. The five captured primitives are
`reach`, `reach_left`, `tilt_right`, `tilt_left`, and `press_right`. Their
source recordings are listed in the [motion documentation](../motion/README.md).

The controller also supports placing, dropping, pouring, waving, and mixing.
Try `Put the glass on the coffee coaster`, `Pour the can into the glass`, or
`Mix the bottle, then move the glass 2 cm left`. These plans use the original
pick-up, transport, wrist, gesture, and release keyframes.

The app streams to the shared `clanka` Rerun viewer on a graphical desktop.
Rerun shows the robot, object poses and dimensions, joint data, tool targets,
and timeline lanes for commands, actions, and the decision model. The
Controller tab records scene edits and command outcomes. Each run includes
the input scene, user command, decision prompts and choices, and action plan.
Each controller instance streams to one active recording. **New recording**
finishes that `.rrd` and starts a separate file from the current scene and
arm pose. Use the recording picker to download any recording or its
blueprint. The files and revision history are saved in `recordings/interface/`.
The RRD stores every simulator tick, including unchanged joint, tool, and
object data. Idle samples are taken every 40 ms. The controller checks how far
the shared viewer has read before sending more live telemetry. If the viewer
stalls while covered or minimized, the controller keeps the latest pending
pose and sends it when the viewer catches up. Replay the RRD for every sample
from that interval. Commands and action transitions are logged throughout.
This applies to the shared local viewer on port 9877. Custom gRPC proxies
receive the full stream. If you close and relaunch the viewer, **New recording**
opens a fresh live connection and keeps the previous RRD available for replay.
The live plots and action timeline query the 30 seconds leading up to the cursor.
Object and tool position trails show the five seconds leading up to the
playback cursor. The recording preserves their full history for replay.

Use `--record-only` to save files without a viewer, `--scene` to start with
another scene, `--arm left` to set the idle tool and initial view, or `--connect` to target an
existing Rerun proxy. The controller is served on loopback.

## Play a virtual tabletop command on Baxter over UDP

The UDP demo uses the default virtual tabletop scene and moves either or both
physical Baxter arms along the simulated path. Gripper actions and object motion
stay in the virtual scene. For a pickup, the planner starts with the arm on the
object's side and can retry the pickup and carry with the other arm. End a command
with `using the right arm` or `using the left arm` to require a particular arm.
Long joint moves accelerate smoothly, cruise at up to
0.20 rad/s, then slow to a stop at the keyframe. Rerun follows physical feedback
at wall-clock speed during these commands.

On the controller computer, start the
[local Kinetic SDK agent](../tools/digital_twin/README.md#local-headless-kinetic-sdk)
with `--motion --command-port 5007`. Stop other physical motion controllers
before starting this mode. Then launch the tabletop controller from the
repository root.

```bash
source .env.twin
python -m interface --demo-arm-udp --arm right
```

Clear the physical workspace and keep Baxter's emergency stop accessible. Enter
a tabletop command and select **Simulate on Baxter**. The controller plans and
checks the path, then sends the arm targets directly to the local agent at
`127.0.0.1:5007` over UDP. Follow measured arm motion in Rerun. Use **Stop Baxter
command** to end the run or Baxter's physical emergency stop for an immediate
stop.

Use `--arm left` to change the default arm or `--hardware-agent-port` to change
the local HTTP port for feedback and lease control. Launch with
`--hardware-calibration` for the separate measured-tabletop workflow.

## Run a tabletop command on Baxter

Set up the SDK host and SSH tunnel using the
[digital twin guide](../tools/digital_twin/README.md#ros-host). The tabletop
controller talks directly to the ROS agent over that tunnel. Run the agent on
the SDK host with `python ros_agent.py --electric-gripper right` for the right
arm or `--electric-gripper left` for the left. The agent uses the Baxter SDK
limb driver adapted from Baxter-Reborn.

Stop the digital twin gateway and other ROS joint command publishers before
running the tabletop controller on hardware. Use Baxter's normal controls to
calibrate and open the selected Rethink electric gripper and enable the robot.
Keep the physical emergency stop accessible.

Create a calibration JSON with these fields:

| Field | Value |
| --- | --- |
| `frame_id` | Name of the measured tabletop frame. Use the same name in the scene JSON. |
| `base_from_frame` | Measured 4×4 rigid transform from tabletop to Baxter base. The tabletop frame has Z up and Z=0 on its surface. Translations are in metres. |
| `tcp_bounds_m` | Three `[min, max]` pairs in tabletop X, Y and Z. Include the starting tool pose and stay within the surveyed area. The Z minimum is at least zero. |

You can replace `base_from_frame` with three measured XYZ points in Baxter base
coordinates, in metres. Use `origin_in_base_m` for the tabletop origin,
`x_point_in_base_m` for a point along tabletop +X, and `y_point_in_base_m` for a
point along tabletop +Y. The controller computes the rigid transform from them.

Supply a separate `scene.json` with the measured object poses and dimensions in
that tabletop frame. Use the existing scene format in
[demo_scene.json](../reasoning/demo_scene.json) as a schema. Measure your own
scene and verify that the stock gripper TCP and motion keyframes fit the props
and fingers installed on your Baxter.

On the controller computer, use the root Python environment with
`motion/requirements.txt` installed. Start the
[Kinetic SDK agent](../tools/digital_twin/README.md#local-headless-kinetic-sdk)
in motion mode for the selected arm, or connect the tunnel from the existing
SDK host. Load the SDK agent's `BAXTER_TWIN_TOKEN` and start the shared Rerun
viewer before launching the controller.

```bash
source .env.twin
./tools/rerun/view.sh --ensure
python -m interface --no-window --arm right --scene scene.json \
  --hardware-calibration calibration.json --connect rerun+http://127.0.0.1:9877/proxy
```

Open `http://127.0.0.1:8775/` on the viewer computer. If your old simulation
controller is still running on that port, close it or supply another `--port`.
Use `--hardware-agent-port` if you forwarded the agent to a different local
port. On Windows, start the viewer first and use the same `python -m interface`
command. Stop the Windows backend with Ctrl+C in its terminal.

1. Enter a command and select **Preview for Baxter**. The preview starts from
   fresh measured joint angles, models an open gripper, and plays in Rerun at
   4× speed. It works with a follow-only agent and reads feedback without
   sending robot commands. Review the entire path. The saved RRD contains every sample and can
   be opened for a complete replay.
2. Select **Execute reviewed motion on Baxter** and confirm the scene and
   workspace are ready. The controller checks that the agent allows motion and
   that Baxter and its electric gripper are ready before it requests a drive
   session. A preview can be used once and expires after three
   minutes. If Baxter moved or the ROS agent restarted, prepare a new preview.
3. Use **Stop Baxter command** to end the software run. After a run, verify the
   real object poses and update the scene before making another preview.

During execution, the controller sends the joint targets from the reviewed
preview. Rerun draws Baxter from measured joint feedback and shows the
**Right/Left hardware angles** and **Hardware tracking error** plots in the same
recording. The planned joint samples and the measured responses share the
timeline, including the acknowledgements received while settling each target.
Object poses show the plan's predicted positions.

Hardware preview accepts actions for the arm selected with `--arm`. The
controller uses a 0.12 rad/s planned joint speed cap, checks fresh feedback,
and waits for the electric gripper to acknowledge grasp and release. It checks
modeled robot contacts and the configured TCP bounds. Verify clearance from
the table, fixtures, obstacles and carried objects on the physical setup. Use
the physical emergency stop for an immediate safety stop. On the first
physical run, verify the ROS topics, gripper acknowledgements, calibration and
stop behaviour.

Run `python -m tools.digital_twin.rerun_follow` in another terminal to see the
measured arm recording alongside the simulated preview.

## Validation

Each command has a run ID and UTC timestamp. Revision directories now contain
`request.json` (input scene, decision and plan), `trajectory.json`, and, for
compiled motion, `validation.json`. Validation checks joint positions, sampled
velocity limits, timing/order, FK at every keyframe and terminal object-pose
consistency. Completion records the number of samples actually consumed.
Release corrections are recorded before props snap to planned poses.

These checks describe kinematic playback. They do not establish collision
clearance, physical grasping, liquid transfer or hardware safety. The controller
starts a new session on process restart; it is not a durable physical-state
store. Telemetry-failure recovery also needs further work before hardware use.
See [the branch validation and Alloy review](VALIDATION.md) for executed runs,
the 12 cm scripted bin drop, and remaining recovery limitations.
