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
