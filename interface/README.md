# Baxter simulation controller

Run from the repository root with the motion dependencies installed.

```bash
python -m pip install -r motion/requirements.txt
python -m interface
```

Open [the controller](http://127.0.0.1:8775/). Pick Offline, JEV, or ChatGPT,
then enter a tabletop command. The controller runs the existing planner and
Baxter motion compiler. Edits and completed commands update the session scene,
and each new command starts from the previous simulated arm pose.

Add an object by entering its ID, tag, and pose. Select an existing object to
move or delete it. Position uses metres in the displayed scene frame. Roll,
pitch, and yaw use degrees. JEV and ChatGPT are available when their API keys
are configured. See the [decision model setup](../reasoning/README.md).

The app streams to the shared `clanka` Rerun viewer on a graphical desktop.
Rerun shows the robot, object poses and dimensions, joint data, tool targets,
and command and action timelines. The Controller tab records edits, selected
models, and command outcomes. The app links to the latest recording and
blueprint. Each session stores its revision history in `recordings/interface/`.

Use `--record-only` to save files without a viewer, `--scene` to start with
another scene, `--arm left` to use the left arm, or `--connect` to target an
existing Rerun proxy. The controller is served on loopback.
