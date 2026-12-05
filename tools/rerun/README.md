# Native RobotSim telemetry and controls

Install the bridge with Python 3.12+ from the repository root:

```bash
./tools/rerun/install.sh
./start-native.sh
```

The launcher builds `rerun/examples/rust/extend_viewer_ui` in release mode
and streams the optimized bridge to the shared viewer on localhost:9877.
The viewer stays open after the bridge stops. If the stock viewer is
already open, close it once before launching the patched controls.
Rust and Linux build prerequisites are described in `rerun/BUILD.md`.
Ubuntu native builds need `build-essential`, `pkg-config`, `libudev-dev`,
`libxkbcommon-dev`, and the other dependencies listed in that guide.

RobotSim must serve its API on localhost:8001.
If the backend checkout contains `scripts/compose.sh`, the launcher starts
its simulator and gateway and stops its browser Studio to avoid rendering
the same robot twice.
For separate source/backend checkouts:

```bash
BAXTER_PROJECT_DIR="/path/to/Clanka-version-rerun-implemented" \
RERUN_SOURCE_DIR="/path/to/patched/rerun" ./start-native.sh
```

This branch's `rerun/` must contain the patched native files.
Using another unpatched source tree will keep the old control behavior.
If RobotSim is already running, no backend checkout is needed.
Use `RERUN_NATIVE_BIN=/path/to/patched/release/extend_viewer_ui` to skip compilation.

To use an existing native viewer instead:

```bash
./tools/rerun/run.sh --connect rerun+http://127.0.0.1:9877/proxy
```

Without `--connect` or `--save`, the bridge starts or reuses the shared viewer.
Native arm controls require the patched viewer.

For the regular Viewer alongside Studio, start Studio with `./start.sh` and
run `./tools/rerun/run.sh` in another terminal. The same bridge sends grouped
joint position, velocity, actuator force and actuator control plots. The
configurable axis ranges affect display only. Use the plot axis zoom or
flags such as `--velocity-range 0.01 --force-range 10` to inspect small signals.

For the optional physical robot connection, see the
[Baxter digital twin guide](../digital_twin/README.md).

For planned joint motion, use the [motion compiler](../../motion/README.md).
It streams to the same viewer by default on a graphical desktop. From a
mise-activated shell, run `rerun path/to/trajectory.rrd` to send a saved
recording to that viewer. Run `mise reshim` after pulling the wrapper config.
`./tools/rerun/view.sh` is the equivalent entry point without mise.
The live bridge and motion replays use the `clanka` application name and
`GradientDark` for their 3D backgrounds.

The repository launchers automatically use OpenGL for legacy Virtio GPU
guests that expose VirGL without Vulkan support. On this configuration the
launcher enables Mesa's float color-buffer extension so Rerun can use the
accelerated adapter. Set `WGPU_BACKEND=vulkan` to select Vulkan explicitly.

## Codex MCP

With Codex and the Rerun CLI installed, register the shared viewer from the
repository root.

```bash
./tools/rerun/setup-mcp.sh
```

The script installs or updates the `rerun` entry in your local Codex MCP
configuration. On a fresh Codex session, the server connects to the existing
viewer at `http://127.0.0.1:9877`. Start or reuse that viewer with
`./tools/rerun/view.sh --ensure` if it is closed.

## Latency changes

Pose reads use the binary snapshot API at 30 Hz, independently of 10 Hz joint
telemetry reads, with separate persistent HTTP sessions.
Each reader retains one pending sample; newer samples replace older ones
while a slow publisher is busy.
The publisher retains at most four samples and rejects samples over 250 ms old.
The default accumulation window is 8 ms, and a bounded SDK flush prevents
silently queueing minutes of outgoing poses after a transport failure.
These are latency bounds on pending bridge work, not a guarantee about GUI FPS.

Metrics are grouped into position, velocity, force and control streams with
one named series per joint/actuator.
Raw double-precision scalar values are preserved; there is no rounding or
noise threshold.
Contact count is retained as an additional telemetry stream.
Static geometry is logged once, only bodies with displayed geometry are
updated, and unchanged poses are skipped.
This keeps a paused simulator from filling history with identical transforms.

Plots query only the latest ten seconds by default.
The custom Viewer uses a 512 MiB process-memory budget and a 64 MiB proxy
history budget, with newest-first delivery to reconnecting subscribers.
Old live history can be discarded when these budgets are reached; use a file
sink for longer recording history.
The budgets use Rerun's garbage collection and are not hard OS RSS limits.

Native feedback polling is now approximately 30 Hz instead of 5 Hz.
Simulation statistics update separately at 2 Hz.
Requests reuse a pooled HTTP client instead of launching `curl` subprocesses.
Workers wake the GUI when replies arrive.
Slider targets stay at the operator's requested value while feedback catches
up, with only the latest unsent target retained per joint.
Motion still requires fresh feedback, explicit live enablement, and the
existing IK convergence and joint-step checks.

Enabling live sliders or viewport translation switches to `log_time` and
Following, so a 1x simulation-time playback cursor cannot progressively fall
behind an accelerated simulator.
For manual playback, disable live motion and use the timeline controls.
These changes concern the MuJoCo simulator, not physical Baxter motion.

## Column API findings

`send_columns` is implemented and tested with explicit wall-time/simulation-time
indexes, transform columns and partitioned multi-series scalar columns.
It bypasses Rerun's micro-batcher; tiny live batches can therefore create more
chunks and overhead rather than improving latency.
The default uses grouped row logging, as recommended for live single samples
in [Rerun's logging documentation](https://rerun.io/docs/logging-and-ingestion/send-data/send-columns).
Try explicit columns with a longer bounded accumulation window when appropriate:

```bash
./start-native.sh --log-api columns --batch-ms 50 --batch-size 4
```

For a lower sample rate, smaller plot window, or adjusted Y range:

```bash
./start-native.sh --rate 20 --telemetry-rate 5 --window-secs 5 --velocity-range 0.1
```

For a disk recording, optionally alongside the live native viewer:

```bash
./start-native.sh --save /tmp/baxter-session.rrd
# Or record without a Viewer:
./tools/rerun/run.sh --save /tmp/baxter-session.rrd --duration 60
```

Recording contains the sampled/coalesced visualization stream, not every
physics step.
Restart the bridge after a scene revision change.
Simulation-time resets are supported; use `log_time` for continuous live playback.

## Measurements and checks

A sequential synthetic SDK-to-file benchmark with 1,200 identical samples,
30 moving bodies, 24 joints and 20 actuators measured:

| Pipeline | Logging + flush | Recording size |
|---|---:|---:|
| Previous row per scalar | 2.12 s | 6.38 MB |
| Grouped rows (default) | 1.54 s | 1.82 MB |
| Two-sample column batches | 2.63 s | 30.06 MB |

These measure SDK/recording cost, not native GUI input-to-display latency.
They are the reason columns are not enabled blindly for the live path.
The live API/file soak initially measured approximately 10 ms p95 sample age,
and approximately 22 ms under concurrent native compilation, with no pending
sample coalescing or expiration.
Console statistics include fetch time, publish time, coalesced samples,
expired samples and recent render sample age; metric histories are bounded.
Use the Viewer's latency panel to distinguish SDK/transport latency from
actual rendering delay; bridge timings exclude the latter.

```bash
./tools/rerun/.venv/bin/python -m unittest discover -s tools/rerun -p 'test_*.py' -v
./tools/rerun/.venv/bin/python tools/rerun/benchmark.py --mode rows --output /tmp/rows.rrd
./tools/rerun/.venv/bin/python tools/rerun/benchmark.py --mode grouped-rows --output /tmp/grouped.rrd
./tools/rerun/.venv/bin/python tools/rerun/benchmark.py --mode columns --output /tmp/columns.rrd
# From rerun/:
cargo clippy -p extend_viewer_ui --all-features
cargo nextest run --all-features --no-fail-fast -p extend_viewer_ui
```
