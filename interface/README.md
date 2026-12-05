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
The controller plays each run at its saved sample times in a background worker. You can
close the browser while a command runs. Scene edits are available between runs.
Use **Stop backend** to shut down the controller backend, simulator and telemetry.
The panel stays available for **Start backend**, which loads the configured scene,
homes both arms, and begins a new recording. Any active command ends at Stop.
Previously written `.rrd` files are available in the recording output directory.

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
to set its height explicitly. Saved virtual props keep the poses you give them,
including overlaps. **Shuffle** sets the props upright, varies the stock demo
positions, and clears placement and pour state.

For `Put the glass on the trash bin`, the demo places the base of the virtual
glass at the top of the bin. Use `Put the glass in the trash bin` to put it inside.
Both commands also work with the virtual props in the UDP demo.
Position uses metres in the displayed scene frame. Roll, pitch, and yaw use
degrees. JEV and ChatGPT are available when their API keys are configured.
See the [decision model setup](../reasoning/README.md).

Try `Move the glass 2 cm left` or `Move the glass 3 cm up, then move the glass
3 cm down`. The planner emits a `move_relative` action for each displacement.
`Slightly` defaults to 5 cm. The simulated arm reaches for the object,
closes its gripper, carries the object with IK, and releases it at the requested
pose. Rerun shows the gripper and object paths. During animation, virtual
props and the tool can pass through the tabletop or other props. The arm
still uses inverse kinematics to reach each target.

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

## Select objects and preview a run

Use **Simulated objects** to edit the virtual scene. For **Camera-detected objects**,
start the team's perception service with its calibrated camera profile and annotated preview.
For the Baxter head camera, run this from the repository root in the perception environment:

```bash
python perception/serve.py --mode live --preview --camera-config perception/config/baxter_camera.yaml
```

The head camera profile uses the ROS calibration service on port 8004. A fixed camera
can instead use the perception service's measured JSON via `--calibration`.
The controller reads `http://127.0.0.1:8003/scene` and the sibling `/preview.jpg`.
Set `CLANKA_PERCEPTION_URL` to the full scene endpoint for another installation.
The Rerun **Live camera** tab shows annotated frames. Live 3D detections and the
controller object list use metric positions in the Baxter base frame. The supplied
perception profile recognises soda cans and cups. For different props, configure
the detector labels and measured dimensions in the perception configuration.

**Simulate only** takes one scene snapshot, plans the command and saves the joint samples.
The revision directory contains `trajectory.json` with both arms' joint names,
positions in radians and relative sample times, and `scene.json` with the source
and run ID. **Preview** plays that same run again. A new camera frame can update
the live overlay while the reviewed trajectory remains fixed. Switch back to
**Simulated objects** to recover the editable scene.

## Play a saved tabletop run on Baxter over UDP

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

Enter the command and click **Execute on Baxter**. For a new command, the
controller snapshots the selected scene and compiles one trajectory from the
measured arm positions. Each accepted target advances the simulated arms and
objects in Rerun alongside physical playback. Measured joints and tracking error
are logged on that timeline. **Stop Baxter command** cancels the run.

**Simulate only** and **Preview** remain available for local playback. When the
command, decision model and scene revision match a saved preview, **Execute on
Baxter** reuses its exact samples. A starting pose mismatch appears in the
controller. **Copy Baxter pose to sim** updates the starting pose for a new preview.
The default controller enables the UDP arm interface. Use `--simulation-only` for
a controller with only local playback controls.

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

1. Optionally use **Copy Baxter pose to sim** to set the simulated starting pose.
2. Enter the command and click **Simulate only**. Review the saved run in Rerun.
   **Preview** replays it locally as often as needed.
3. Click **Execute on Baxter** once to replay it using the configured arm and electric gripper.
   The adapter checks the measured start, joint limits and calibrated
   workspace. It schedules the saved targets by their relative timestamps and checks
   gripper acknowledgements before leaving a grasp or release. If Baxter cannot follow
   the saved motion or timing, the controller reports the failure.
4. Use **Stop Baxter command** to end physical playback. Rerun shows measured
   joint angles and tracking error during execution.

Run `python -m tools.digital_twin.rerun_follow` in another terminal to see the
measured arm recording alongside the simulated preview.
