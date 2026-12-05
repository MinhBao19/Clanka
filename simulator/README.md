# Interactive Baxter tabletop simulator

The default now uses the pulled `motion/` implementation: the real Baxter
MuJoCo model, authored action keyframes, joint-limit-constrained IK, quintic
trajectories and generated voxel props. The legacy floating-tool backend is
available only with `--backend tool`.

From the repository root (Python 3.12+ for the pinned Rerun SDK):

```bash
./tools/rerun/install.sh
./start-simulator.sh
```

Open **http://127.0.0.1:8768**. The browser is a control panel only; it does not render the scene.
Rerun opens separately with a 3D table, object
poses and labels, both Baxter arms and grippers, intended targets and execution evidence.
The installer also installs `motion/requirements.txt` (MuJoCo and SciPy).
No Docker, RobotSim server or physical Baxter connection is needed.

Use the **Rerun display** controls to show/hide object labels, intended targets
and the trajectory guide. These change visualization, not execution state.
The control panel reports the last submitted telemetry time and any SDK errors;
submission is not proof the viewer rendered a frame.

1. Choose a task or enter a command. Offline uses the deterministic reasoning
   chooser; JEV uses the existing `.env`/exported TYPESAFE settings.
2. Generate the plan. Play advances execution at 20 fixed ticks per simulated
   second. Pause freezes simulation time; Step action completes one action and
   pauses after that action. Stop freezes the current state; Play can resume an
   unfinished Baxter command from its current sample. Completed actions are not replayed.
3. The scene JSON is read only. There is no Reset or Apply scene button. New
   commands use current poses, placement/disposal relationships, and current joint
   and gripper states. Supply `--scene` for the initial configuration of a new
   session; it must already be calibrated into `base`, in metres, Z up.
4. Select a fault before or during execution: stalled tool or dropped object.
   Check that execution fails rather than accepting the planner's success claim.
5. Inspect validation in the GUI or download the evidence snapshot. Detailed
   local evidence is saved under `recordings/tabletop/<run-id>/` (Git ignored).

Other launch modes:

```bash
./start-simulator.sh --save recordings/tabletop.rrd
./start-simulator.sh --connect rerun+http://127.0.0.1:9877/proxy
./start-simulator.sh --no-rerun  # explicit headless/browser-only testing
```

The last command explicitly disables Rerun. Telemetry failures are displayed
in the GUI, never silently treated as an execution success. A separate publisher
retains one latest snapshot and counts superseded visualization samples; a slow
viewer does not create a FIFO of obsolete execution poses. Every execution tick
still writes local evidence. No unbounded in-memory trajectory is retained.

## Persistent commands and responsiveness

After a command completes, enter the next one without resetting. For example:
move the glass to the coaster, then put the glass into the bin. Repeating an
already-satisfied request produces a warning dialog and leaves the scene intact.
Unsupported, ambiguous or unreachable actions also produce warnings. Pouring
history is modeled as logical state only; it is not measured liquid evidence.
Moving an occupied support/container requires moving its contents first.

`recordings/tabletop/session-state.json` atomically checkpoints completed-action
boundaries and stopped state. Normal restarts restore scene relationships,
joints, grippers and the interrupted trajectory cursor. An interrupted command
is stopped, not automatically replayed. Resume it with Play, especially if an
object is still held. Changing backend, active arm or robot model/keyframes against
an existing checkpoint is rejected. Corrupt or incompatible checkpoints stop
startup and are preserved for inspection/reconciliation; they never silently
reinitialize the scene.
There is no undo/reset API. The guarantee covers these local checkpointed states,
not power-loss durability, physical robot state or arbitrary manual file edits.

Planning and IK run asynchronously; the GUI shows planning progress. Control
requests wake the execution publisher immediately rather than waiting behind
planning or a backlog of render frames. Step action is asynchronous too. The
browser refreshes at 50 ms and the simulator ticks at 50 ms. There is **no
zero-latency guarantee**: provider reasoning, computation, scheduling and rendering
still take time. Last telemetry submission is not a viewer-render acknowledgement.

A local 30-command play/pause check measured median 2.17 ms, p95 3.68 ms and
maximum 4.62 ms HTTP acknowledgement latency; initial planning acknowledgement
was 13.24 ms. These figures are from one local simulation check, not an end-to-end
visual latency measurement or a performance guarantee on another laptop.

## Architecture and proof boundary

`reasoning` selects objects/actions. `Executor` keeps an immutable copy of the
plan and executes it against `KinematicBackend`; it does not copy the planner's
final scene into observed state. The browser only sends commands and displays
snapshots. Rerun is a telemetry consumer, not the control authority.

For attachment, `T_tool_object = inverse(T_base_tool) @ T_base_object`.
Object targets are converted using `T_base_tool_target = T_base_object_target @
inverse(T_tool_object)`. Translation interpolates linearly; orientation follows
an axis-angle rotation. Completion uses independent simulated pose error
checks (5 mm, 0.03 rad), action preconditions and timeouts.

The default `BaxterExecutor` compiles `reasoning` actions using
`motion.trajectory.compile_trajectory` and `BaxterKinematics`. IK failures stop
planning before the GUI becomes ready. `--arm right` is the default;
`--arm left` chooses the other arm. During playback each tick evaluates body
transforms and tool FK from the compiled joint vectors. Rerun reuses
`motion.rerun_export` robot geometry and `motion.voxels` object meshes, not generic
placeholder boxes. Meshes are cached; moving objects update their transforms.
The GUI also exposes the newly pulled ChatGPT/OpenAI provider alongside JEV and
offline decisions. Credentials use the existing reasoning environment loader.

This remains **kinematic trajectory playback**, not dynamic contact simulation.
Joint and keyframe checks are modeled, but collision checking, grasp forces,
slipping and liquid transfer are not. The original motion compiler imposes the
planned object pose at release. `release_pose_snap` events record the before/after
poses and displacement; final placement error therefore does not independently
prove successful physical release or settling. Validation explicitly reports
`collision_checked: false` and `physical_task_validated: false`.

The old virtual-tool model remains available for isolated contract tests:

```bash
./start-simulator.sh --backend tool
```

For the final robot, retain the action/run IDs and evidence format, but execute
through a measured-feedback Baxter adapter with calibrated frames, controller
tracking, collision checking and gripper sensing. No ROS or physical command
publishers exist in this simulator.

## Evidence and Alloy

Each run produces:

- `manifest.json`: schema version, original scene/plan, canonical plan SHA-256,
  timestep, units, frame, backend identity, tolerances and assumptions.
- `events.jsonl`: sequence/tick, run/action IDs, simulation time, wall-clock and
  monotonic timestamps, intended tool/object targets, observed state per tick,
  completed steps, failures and operator commands.
- `validation.json`: terminal execution state, per-step and final object pose
  errors, simulated-motion result and explicit hardware/liquid proof limits.
  Terminal JSON files are written atomically; evidence I/O failure fails execution.

Attach these JSON/JSONL files in Alloy chat for one-off review. They are not
MCAP recordings and do not automatically become replayable Alloy missions.
For future physical trials, record these same correlated events with ROS joint,
gripper, camera and TF feedback in ROS 1 bags or MCAP and upload a mission using
Alloy's supported ingestion route. Keep `.rrd` for Rerun; don't assume Alloy
accepts it. No credentials are embedded and no recordings are uploaded automatically.

Suggested Alloy review prompt:

> Compare manifest intention with observed execution events. Check action order,
> contiguous evidence sequences, object identity, attachment, tool/object transform
> consistency, error tolerances, failures and cancellation. Identify the earliest
> mismatch by run and action ID. Separate simulated-motion pass from physical
> grasping, collision safety and liquid transfer, which these logs cannot prove.
> Mark missing evidence as unverifiable; never use planner success as outcome proof.

Alloy's design guidance was consulted during implementation. It does not decide
real-time motion or provide hardware sign-off. Recurring reports/automations are
not created by this program.

## Tests

```bash
tools/rerun/.venv/bin/python -m unittest discover -s tests -p test_simulator.py -v
# With pytest installed:
tools/rerun/.venv/bin/python -m pytest tests/test_simulator_baxter.py tests/test_simulator_session.py tests/test_motion_trajectory.py tests/test_motion_voxels.py tests/test_motion_rerun.py -q
```

Tests cover placement, disposal, multiple-source pouring, grasp transforms,
unknown actions/objects, invalid sequencing/frames/workspace, pause/stop,
stall/drop failures, immutable plans and saved evidence.

See [the validation record](VALIDATION.md) for the executed campaign and Alloy review limits.
