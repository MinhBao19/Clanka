# Baxter motion planning and replay

The motion compiler reads the reasoning action JSON and the tagged scene used
to generate it. It solves Baxter's arm keyframes with the MuJoCo model from
RobotSim and exports a joint trajectory, a Rerun recording, and a blueprint.

## Run the tabletop demo

From the repository root:

```bash
python3 -m pip install -r motion/requirements.txt
python3 -m reasoning plan --mode offline \
  --command "Pour the bottle and can into the glass." > /tmp/baxter-actions.json
python3 -m motion --actions /tmp/baxter-actions.json \
  --scene reasoning/demo_scene.json --output /tmp/baxter-trajectory.json
```

On a graphical desktop this opens or reuses the shared Rerun viewer. Use
`--record-only` to create files without a viewer. In a mise-activated shell,
`rerun /tmp/baxter-trajectory.rrd` sends the saved file to the same viewer.

The CLI accepts the reasoning response or its `actions` array. Scene poses and
action target poses use row-major 4×4 matrices with translation in metres. The
compiler works in the Baxter base frame. For a different scene frame, supply a
calibrated `base_from_frame` transform in the scene JSON.

The demo starts both arms at the simulator's home pose and uses the right arm
for manipulation. Select `--arm left` for a scene reachable from the left.
Each timestamp has two seven-element vectors per arm, `positions_rad` and
`velocities_rad_s`, plus `gripper_open` on a 0-to-1 scale. The JSON includes
the joint names and records the requested and achieved tool poses, object poses,
action phases, and the joints controlled by the keyframe.

## Keyframes and IK

[keyframes.json](keyframes.json) contains editable, authored simulation clips for
pick, move, tilt, return upright and release. Pass `--keyframes FILE` to use
your own clips. A clip specifies:

- A pose reference of `object`, `destination`, or `current`. Object and
  destination offsets are in their local frames. A current-pose offset is in
  the Baxter base frame.
- A minimum segment duration and optional normalized gripper opening.
- A sparse `joints_rad` map using Baxter joint names or suffixes such as
  `w2`. Entries can be absolute radians, `"hold"`, or an object with
  `delta_rad` relative to the previous keyframe.
- An optional attach or release event using `attachment: "grasp"` or
  `attachment: "release"`.

The remaining joints solve with damped seed regularization, the MuJoCo Jacobian,
and Baxter joint limits. A tool pose that cannot reach its keyframe within the
solver tolerances stops compilation with the action and phase. Between keyframes,
the compiler uses smooth quintic joint interpolation and time-scales each
segment to stay within the joint velocity limits. The other arm stays at home.

## Rerun

The `.rrd` includes a default blueprint and the CLI also exports it as `.rbl`.
The viewer shows both Baxter arms and grippers, object poses, tool targets
and forward kinematics, tracking error, joint angles and speeds, locks, and
action events. The exporter sends timeline samples in column batches using
`send_columns`. Use `--connect` with a proxy URL to direct the stream to a
different viewer.

The 3D view shows the last five seconds of object, tool target, and achieved
tool position trails relative to the playback cursor. The recording contains
the full paths.

The **Timeline** shows the input command, numbered steps such as `1 Pick`, and
short phase labels on `sim_time`. The **Action log** includes the object IDs.
Reasoning output includes the original command. For a bare action array, pass
`--command "…"`. A combined plan can supply `command_segments` with entries such as
`{"action_index": 0, "command": "Pour the bottle into the glass."}` to mark
where each command starts in its zero-based action array.

Recordings from the web interface include a **Controller** tab with the
scene, operation status, selected decision backend, and action plan when available.

Every telemetry plot has a fixed, locked vertical axis. Joint plots use the
Baxter limits, grippers use their normalized range, and tool error and plan
plots get a range computed once from the full recording.

Scene props use object-local voxel meshes. Rerun animates each mesh with the
same transform as its origin, axes, and `object_poses` in the trajectory JSON.
The trajectory includes `object_sizes_m` and `object_size_sources`.
Rerun logs `size_m` and `size_source` on each prop. The default sizes are full local
X/Y/Z mesh bounds. When the input scene supplies `size_m`, the viewer scales
the voxel shape to those extents while keeping its pose origin fixed.
The simulated grasp captures the actual tool-to-object transform at attachment.
On release, the replay publishes the placement pose from the action plan.

This is kinematic simulation. The built-in clips are representative keyframes,
and attached props are replayed using the tool pose. Calibration, collision
clearance, contact dynamics and tracking on physical Baxter still require
validation.
