# Baxter motion planning and replay

The motion compiler reads an action plan and the tagged scene that produced it.
It produces a two-arm joint trajectory, a Rerun recording, and a blueprint.

## Run the tabletop demo

From the repository root:

```bash
python3 -m pip install -r motion/requirements.txt
python3 -m reasoning plan --mode offline \
  --command "Reach toward the glass, then tilt left." > /tmp/baxter-actions.json
python3 -m motion --actions /tmp/baxter-actions.json \
  --scene reasoning/demo_scene.json --output /tmp/baxter-trajectory.json
```

The CLI accepts the reasoning response or its `actions` array. Each action
identifies a motion and its object when applicable. Captured and directional
actions also identify their arm. Scene
poses are row-major 4×4 matrices with translation in metres. For a scene
outside the Baxter base frame, supply a calibrated `base_from_frame` matrix.

Each timestamp contains seven joint positions in radians and seven joint
velocities in radians per second for each arm, plus normalized gripper
openings. It also includes requested and achieved tool poses, object poses,
and action phases. Each sample identifies its active arm. The other arm
holds its last pose.

## Import passive captures

The [saved capture catalog](passive_actions.json) contains windows taken from
12 Baxter-Reborn recordings.

| Primitive | Limb | Recordings |
| --- | --- | ---: |
| `reach` | Right | 4 |
| `reach_left` | Left | 3 |
| `tilt_right` | Right | 2 |
| `tilt_left` | Left | 2 |
| `press_right` | Right | 1 |

To regenerate the catalog, pass the original ZIP or the extracted directory:

```bash
python3 -m motion.import_passive_actions ~/Downloads/passive_actions.zip
```

The importer checks the robot-state row counts against the export's quality
reports and stores a hash of the controller configuration. It extracts a
two-second window from each recording at 250 ms intervals. Samples are ordered
by the simulator's joint names. Small measured deviations from joint limits
are clipped and samples farther outside the limits are discarded. Episodes
are ranked per primitive by reach displacement, tilt rotation, or the
out-and-back press stroke. The compiler tries the ranked clips in order when
solving a target pose.

The export's FK frame is unverified, so the simulator reconstructs the
captured motion from measured joints using its own MuJoCo model. Reaches and
object-targeted motions use the current object's pose and dimensions to
position the captured motion. Press aligns the captured stroke profile to the
object's top surface. A free-space tilt applies the recorded wrist offsets
relative to the current wrist position. The simulator enforces joint and
velocity limits and rejects TCP paths that cross the tabletop. These are
simulator primitives. The source captures contain no gripper commands or
object-contact observations.

## Directional movement

`move_relative` composes a captured reach, a simulated gripper attachment
and an IK transport. Supply an object ID, arm and XYZ offset in metres in
the scene frame. For example, moving the glass 2 cm left in the demo scene
uses this action.

```json
{"action": "move_relative", "arm": "right", "object_id": "glass_1", "offset_m": [0, 0.02, 0]}
```

The object follows the tool during transport and retains its starting
orientation. Try “Move the glass slightly up” followed by “Move the glass
slightly down” to lift it 5 cm and return it to the table. Gripper attachment
for this action is modeled in the simulator.

## Tabletop manipulation

The simulator also accepts the original seven keyframed actions in
plan JSON. `pick_up` and `release` control the simulated gripper and
attachment. `move_to` transports a held object to the requested transform.
`tilt_wrist` and `return_upright` perform the two wrist motions in a pour.
`wave_object` sweeps the held object and `mix_wrist` rotates it back and
forth. These actions can run in sequence with captured and directional
actions. For example, “Drop the trash into the bin, then reach toward the
glass” performs the transfer before the captured reach.

The editable profiles in [keyframes.json](keyframes.json) define pose
references, offsets, minimum durations and gripper opening. A keyframe can
hold specific joints, set their angles or apply relative wrist offsets. The
compiler solves the remaining joints with IK. To test another set of
profiles, pass `--keyframes FILE` to the motion CLI.

## Rerun

Use `--record-only` to save files without a viewer. On a graphical desktop
the default opens or reuses the shared viewer. A saved recording can be sent
with `rerun /tmp/baxter-trajectory.rrd`. Use `--connect` to name another
proxy. The recording includes the blueprint and the CLI saves it as `.rbl`.

The 3D view shows the latest five seconds of tool and object paths. Joint
markers show angles and distinguish IK, recorded wrist motion, and held
joints. The action timeline labels steps such as `1 Reach` and `2 Tilt L`.
The controller records the decision model, command, scene and plan. Captured
keyframes name their source episode. The simulator generates the grasp,
transport and release phases of `move_relative`.

Object voxels and their dimension boxes use the same transforms as the
trajectory. XYZ extents are also logged at `/telemetry/objects/<id>/size_m`.
