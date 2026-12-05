# Adopted interface validation — 5 December 2026

Scope: `rowan/interface`, commit `d13d9062ba8aed7d516027c8a35a9aa1c7e65c21`
plus the local warning/validation changes. Earlier `simulator/` results do not
validate this implementation. No physical robot commands were issued.

## Local checks

121 targeted tests passed using:

```bash
tools/rerun/.venv/bin/python -m pytest tests/test_interface.py tests/test_interface_validation.py tests/test_motion_trajectory.py tests/test_motion_voxels.py tests/test_motion_rerun.py tests/test_reasoning_offline.py tests/test_reasoning_planner.py tests/test_reasoning_jev.py tests/test_reasoning_openai.py tests/test_reasoning_demo.py -q
```

The tests exercise the actual HTTP controller and simulator child process,
recording downloads/readback, stop/start-child resume, stale revision rejection,
occupied-support rejection, unsupported/missing-object/already-satisfied requests,
and real unreachable IK at x=4 m. Invalid trajectory fixtures cover nonfinite
joints, joint/velocity limits, non-increasing times, missing actions/terminal
keyframes, FK errors and terminal pose mismatch. Rejected requests do not start
playback, and their scene and starting joints remain unchanged.

The browser independently showed the **Command cannot run** modal for an
unsupported command. Async playback errors are also surfaced through run status;
arbitrary browser races or failure recovery were not exhaustively tested.

## Timed execution campaign

Launch used `python -m interface --port 8776 --no-window --record-only
--output-dir recordings/interface-alloy-validation`. Each command used the
previous scene and arm pose. The GUI API invoked the real timed simulator;
completion was awaited rather than jumping to the final frame. All times below
are on 5 December 2026 in Australia/Sydney (UTC+11).

| Intention | Start | Run ID | Evidence |
|---|---|---|---|
| Pour bottle and can into glass | 14:58:02.937680 | `89f0ed25bb424b0ea64685450ae3d81a` | 12 actions; 699/699 samples consumed |
| Glass to coaster | 14:58:26.689436 | `9ad45c39dd1d44fab46ddb56a555a6ee` | 3 actions; 183/183 samples |
| Repeat glass-to-coaster | 14:58:32.914514 | `8dad27ac9e4040968fed42dd581e84f2` | Already satisfied; no playback |
| Glass, bottle and trash into bin | 14:58:32.930069 | `e1e027c9cd1f4ff7bad449a5bff1aec8` | 9 actions; 452/452 samples |
| Wave can | 14:58:48.263435 | `66bc75d30fa04fc89195b07887527032` | 4 actions; 191/191 samples |
| Mix can | 14:58:54.832436 | `5470e824ca9647afb7e4e07d9b47359e` | 4 actions; 206/206 samples |
| Play a song | 14:59:01.850238 | `8e6ac016efa84d9c939c127b4b31916d` | Unsupported; warning; no playback |
| Move missing spoon | 14:59:01.866678 | `de4ace51e1de4dada04699f49f21854f` | Clarification required; warning; no playback |

Five positive runs consumed 1,731 samples across 32 actions and 83 IK knots.
Maximum recomputed knot errors were 2.184e-6 m and 1.1931e-5 rad, below configured
4 mm / 0.06 rad tolerances. These are model residuals, not measured robot errors.
Sampled terminal transforms agreed with intended transforms within 1e-6 m/rad.
Relationships and pour history remain planner-derived logical state.

Local evidence (Git ignored): [summary](../recordings/interface-alloy-validation/summary.json),
[recording snapshot](../recordings/interface-alloy-validation/verified.rrd), and
[Alloy responses](../recordings/interface-alloy-validation/alloy-review.json).
Per-revision request/trajectory/validation files are in the campaign session
directory. Dependencies: MuJoCo 4.1.0, NumPy 2.5.5, SciPy 1.18.1, Rerun 0.45.0.
MJCF SHA-256: `ea9aa6f127e8d85adda2ee0763ada7f4d8d61ffd9befcacb79bc35d2fc77d688`.

## Rerun readback

Recording ID `2378d2ec-e5db-4a26-84e9-816adf0a2622` contains matching terminal
translations for all six objects within 1e-6 m. There are 1,523 right-arm joint
rows. The exporter intentionally suppresses consecutive identical values:
reconstructing that policy from all 1,736 input rows (including five baseline/
no-op rows) yielded exactly 1,523 changes. Ordered vector equality with the
recording passed. This verifies changed position values/order, not every other
channel, dwell duration, timestamp accuracy or native-viewer pixels.

## Alloy comparison and remaining limits

Alloy conversation `e54493c5-5fab-4d55-88fa-d5ef64d1d167` reviewed the supplied
numeric excerpts and local check results. It did not access the local files or
independently execute tests. The connected workspace contains only an unrelated
onboarding drone mission; no Baxter mission IDs or remotely accessible evidence
URLs exist for this campaign. No reports or automations were created.

Alloy's assessment supports guarded kinematic playback within checked constraints.
It highlighted the bin-release correction: at sample 114 / action 2 of disposal,
glass z changes from about 0.220000025 m to 0.100000000 m. This **12 cm scripted
drop** is imposed by the compiler; it does not simulate falling, settling or
contact. Post-snap zero terminal error establishes assignment/recording consistency,
not independently achieved placement. Pouring and mixing likewise validate their
motion representations, not physical liquid outcomes.

Remaining hardware blockers include collision/contact, grasp stability,
acceleration/jerk and measured actuator tracking. Normal child stop/start resume
was tested, but controller restart starts a new session and arbitrary crash
reconciliation is unverified. In particular, the current telemetry-exception
handler clears pending playback and publishes the pre-run scene after a partial
run; that is unsuitable for physical-state recovery. A feedback-based executor
must retain/reconcile measured joints, grasp and object state before further
hardware motion. The success flag is explicitly `physical_task_validated: false`.
