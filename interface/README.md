# Baxter simulation controller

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
The controller plays motion in real time in a background worker. You can
close the browser while a command runs. Scene edits are available between runs.
Use **Stop backend** to shut down the controller backend, simulator and telemetry.
The panel stays available for **Start backend**, which loads the configured scene,
homes both arms, and begins a new recording. Any active command ends at Stop.
Previously written `.rrd` files are available in the recording output directory.

Use `--no-window` to serve [the controller](http://127.0.0.1:8775/) without
opening Firefox. The desktop panel uses `xprop` from `x11-utils`. Set
`CLANKA_FIREFOX` to use a specific Firefox executable.
Drag the strip at the top to move the window.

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
Each simulator tick records a full telemetry sample, including unchanged joint,
tool, and object data. Idle samples are taken every 40 ms. The live stream
groups rows for up to 65 ms, and the file writer batches them separately.
Each tick sends the robot's named body transforms together in one Rerun chunk.
The live plots and action timeline query the 30 seconds leading up to the cursor.
Object and tool position trails show the five seconds leading up to the
playback cursor. The recording preserves their full history for replay.

Use `--record-only` to save files without a viewer, `--scene` to start with
another scene, `--arm left` to set the idle tool and initial view, or `--connect` to target an
existing Rerun proxy. The controller is served on loopback.

## Run a tabletop command on Baxter

Use a Rethink electric gripper on the selected arm. Set up the ROS SDK and SSH
tunnel in the [digital twin guide](../tools/digital_twin/README.md). On the SDK
host, start `python ros_agent.py --electric-gripper right` for the right arm.
Keep other command publishers stopped. Use Baxter's normal commissioning
procedure to calibrate and open the gripper and enable the robot. Keep the
physical emergency stop accessible.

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

With `BAXTER_TWIN_TOKEN` set to the same secret on both hosts and the Rerun viewer
running, start the controller from the repository root.

```bash
python -m interface --no-window --arm right --scene scene.json --hardware-calibration calibration.json --connect rerun+http://127.0.0.1:9877/proxy
```

Open `http://127.0.0.1:8775/` on the viewer computer. If your old simulation
controller is still running on that port, close it or supply another `--port`.
Use `--hardware-agent-port` if you forwarded the agent to a different local
port. This launch also works on Windows. Stop the Windows backend with Ctrl+C
in its terminal.

1. Enter a command and select **Preview for Baxter**. The preview starts from
   fresh measured joint angles, models an open gripper, and plays in Rerun at
   4× speed. It works with a follow-only agent and reads feedback without
   sending robot commands. Review the entire path.
2. Select **Execute reviewed motion on Baxter** and confirm the scene and
   workspace are ready. The controller checks that the agent allows motion and
   that Baxter and its electric gripper are ready before it requests a drive
   session. A preview can be used once and expires after three
   minutes. If Baxter moved or the ROS agent restarted, prepare a new preview.
3. Use **Stop Baxter command** to end the software run. After a run, verify the
   real object poses and update the scene before making another preview.

Only the selected arm receives joint commands. The controller uses a 0.12 rad/s
planned joint speed cap, checks fresh feedback, and waits for the electric
gripper to acknowledge grasp and release. It checks modeled robot contacts and
the configured TCP bounds. Verify clearance from the table, fixtures, obstacles
and carried objects on the physical setup. Use the physical emergency stop for
an immediate safety stop. On the first physical run, verify the ROS topics,
gripper acknowledgements, calibration and stop behaviour.

Run `python -m tools.digital_twin.rerun_follow` in another terminal to see the
measured arm recording alongside the simulated preview.
