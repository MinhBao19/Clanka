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
Commands that are unsupported, ambiguous, already satisfied, or fail motion
checks open a **Command cannot run** warning. No command playback starts and
the scene and arm pose are retained. An occupied support/container must have
its contents moved first. Fix the command or scene and submit it again.
Use **Stop simulator** to shut down the simulator process. **Start simulator**
launches a new process and resumes unfinished playback in the active recording.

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

Try `Wave the bottle around` or `Mix the contents of the glass`. Baxter
lifts the chosen object, performs the gesture, and returns it to its starting pose.

The app streams to the shared `clanka` Rerun viewer on a graphical desktop.
Rerun shows the robot, object poses and dimensions, joint data, tool targets,
and timeline lanes for commands, actions, and the decision model. The
Controller tab records scene edits and command outcomes. Each run includes
the input scene, user command, decision prompts and choices, and action plan.
Each controller instance streams to one active recording. **New recording**
finishes that `.rrd` and starts a separate file from the current scene and
arm pose. Use the recording picker to download any recording or its
blueprint. The files and revision history are saved in `recordings/interface/`.
Motion samples stream as they become due and contain only changed values.
Live single-sample telemetry uses Rerun's row API, and multi-sample telemetry
uses `send_columns` batches. While the simulator is idle, a clock update
keeps the Rerun timeline advancing every 40 ms.
Object and tool position trails show the five seconds leading up to the
playback cursor. The recording preserves their full history for replay.

Use `--record-only` to save files without a viewer, `--scene` to start with
another scene, `--arm left` to use the left arm, or `--connect` to target an
existing Rerun proxy. The controller is served on loopback.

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
