# RobotSim Rerun bridge

From the repository root, start Studio with `./start.sh`. In a second terminal:

```bash
./tools/rerun/install.sh
./tools/rerun/run.sh
```

The installer creates `tools/rerun/.venv/` and installs `requirements.txt`.
Python 3.12+ is required by the pinned NumPy version; Ubuntu 24.04 includes it.
Select another installed interpreter with `RERUN_PYTHON=python3.12` if needed.
The default API is `http://localhost:8001`. Override it with `--url` if needed.

The bridge supplies a large 3D view and four grouped plots with locked,
configurable Y ranges. Tiny solver fluctuations around zero remain recorded
without dominating plots through automatic scaling. Raw joint and actuator
scalar values are logged without rounding or thresholding. Ranges are display
settings, not physical limits; out-of-range values remain recorded. Unlock the
scalar axis zoom in the Viewer to inspect small signals, or choose ranges:

```bash
./tools/rerun/run.sh --velocity-range 0.01 --force-range 10
```

Rerun scalar plots retain double precision. Its 3D meshes and transforms use
float32, as does RobotSim's rendering snapshot. Additional printed decimals
cannot change those storage formats. Mesh normals are calculated with NumPy
without requiring SciPy.

The layout is applied on startup. Restart the bridge to apply layout changes,
or after a scene change or simulator reset. Old recordings are not changed.

```bash
mkdir -p recordings
./tools/rerun/run.sh --save recordings/session.rrd
# Ctrl+C to stop, then:
./tools/rerun/.venv/bin/rerun recordings/session.rrd
```
