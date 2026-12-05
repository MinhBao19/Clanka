# Simulator validation — 5 December 2026

## Persistent commands and responsive controls

122 targeted reasoning, motion, renderer and simulator tests passed after the
persistent-session changes. The session regressions cover placement followed by
disposal without a reset, sequential can/bottle pouring, repeated and empty-source
requests, a nine-action multi-object disposal, occupied-support rejection,
completed-state restart, interrupted-held-command resume without replaying pickup,
corrupt checkpoint rejection, arm-identity rejection, duplicate inflight requests
and cancellation of a slow planning result.

An actual local HTTP run completed placement with run ID
`9ce5d87ab24d43e3a7916d2f4697a174`. Thirty Play/Pause acknowledgements measured
median 2.17 ms, p95 3.68 ms and maximum 4.62 ms; initial planning acknowledgement
was 13.24 ms. Rerun file submission reported no error. These timings measure HTTP
acknowledgements, not intent-to-motion, network hardware or viewer display latency.
Execution and browser refresh use 50 ms intervals. Provider/IK planning is
asynchronous and can still take longer; visualization queues retain one latest
snapshot instead of accumulating obsolete poses.

The server was stopped and restarted against the same output directory: the
glass remained on `coaster_1`, and repeating the placement produced the
already-done warning. A second server against that session was rejected by its
exclusive lock. The separate GUI was exercised in the browser: there was no
Reset control, current scene JSON was read only, and an already-done command
opened the Command warning modal. Invalid commands leave the scene intact.

Checkpoints include an integrity digest, schema/backend identity, model/keyframe
signature, active arm, trajectory digest, live joints/objects and trajectory
cursor. Incompatible or corrupt saved state stops startup for reconciliation;
it never silently restores the initial scene. Interrupted execution resumes only
on explicit Play. Boundary checkpoints and orderly shutdown were tested; power
loss durability and reconciliation against measured physical state were not.

Alloy reviewed the supplied persistent-session evidence and design in
conversation `77c6fc76-e376-42a9-bca0-d80d391ab4fc`. Its review supported the
state-aware execution approach and emphasized transactional planning, cancellation,
checkpoint identity and the distinction between low acknowledgement latency and
end-to-end rendering. Those safeguards are implemented and locally checked.
Alloy did not independently run the tests or inspect the local GUI. No mission
IDs apply: these are local simulator runs, not ingested field recordings.
No report or automation was created.

## Current pulled-model integration

The default executor now uses `motion/` from the pulled branch, with the real
Baxter MJCF and generated voxel meshes. The legacy-tool results below describe
the earlier backend and must not be interpreted as current Baxter-model evidence.

111 targeted reasoning, motion, voxel, renderer and simulator tests passed.
New real-model tests cover full joint playback, both arms, pause/fault handling,
IK rejection before readiness, and Rerun recording readback. The SDK CLI verified
the recording and found robot body/geometry paths, glass and bottle voxel meshes,
and joint telemetry. HTTP plan/step produced completed placement with 53 body
transforms and no telemetry error; the browser displayed the same model identity.
A sample placement compiled 130 samples. Endpoint FK errors were at most about
6.27e-8 metres and 3.37e-7 radians. These are model calculations, not hardware
measurements.

Alloy reviewed this evidence summary in conversation
`77c6fc76-e376-42a9-bca0-d80d391ab4fc` and assessed the model-based architecture as
matching the intention. It did not inspect files itself. It highlighted the
compiler release-pose snap; the executor now explicitly records pre/post release
pose changes and exposes that policy in validation. It checks FK at keyframes,
not whole-path Cartesian tracking, collisions, contact or physical safety.
No physical robot commands, Alloy reports or automations were created.

## Earlier legacy-tool validation record

Scope: the standalone kinematic tabletop executor on `rowan/reasoning`.
No physical Baxter commands were issued. Existing deleted bridge/robot files
were left unchanged; this program does not depend on those modules.

## Local checks

Twelve regression tests pass via:

```bash
tools/rerun/.venv/bin/python -m unittest discover -s tests -p test_simulator.py -v
```

Coverage includes placement, disposal, multiple-source pouring, tool/object
transform preservation, pause/terminal stop, invalid actions/objects/order,
frame/workspace rejection, timeout, object loss, evidence I/O failure,
180-degree rotation interpolation, immutable caller plans, and bounded
asynchronous telemetry. HTML GUI Generate plan and Step action were exercised
in the browser through all three placement actions; completed pose and empty
attachment were visibly verified. HTTP Play/Pause/Step were also exercised,
including a frozen simulation clock during pause. Rerun 0.45 file streaming
completed without a telemetry error. Shell/Python syntax and diff whitespace
checks passed. This is not a complete browser race or hardware test campaign.

## Recorded campaign

Evidence is local under `recordings/tabletop-validation/` (ignored by Git).
The summary is `summary.json`; per-run manifests, all tick observations,
action-boundary events and terminal validation are in run-ID subdirectories.

| Case | Run ID | Result |
|---|---|---|
| Placement | d9fd0a442fc1483594e1b4f745d91882 | Completed, simulated endpoint pass |
| Bottle + can pouring motion | c5f8254a1bd04cfdbcc9e1a9f548c810 | Completed, simulated endpoint pass; liquid unverifiable |
| Stalled tool | 381d946c27cd45fdb73e62c81f93c883 | Failed by timeout; no false success |
| Lost object | 5791ab487da145f1b1aa7b80228ea731 | Failed on the loss-injection tick; no later action executed |

Sequence numbers were checked locally for contiguous evidence in all four runs.
Do not confuse locally checked continuity with an independent remote audit of
all tick records.

## Alloy review and resulting changes

Alloy was consulted for architecture and then given actual local action/event
excerpts for intention-versus-observation comparison. Conversation ID:
`77c6fc76-e376-42a9-bca0-d80d391ab4fc`.

It independently recomputed placement error (about 1.39e-17 m) and confirmed
release preserved the endpoint. Its first pouring review could only corroborate
ordering because the excerpts inadvertently included glass poses rather than
the acted-on bottle/can poses. Corrected completed-step records were supplied.

In its final review, Alloy independently recomputed all eight explicit pouring
pose targets: maximum position residual about 2.78e-17 m, maximum rotation-entry
residual about 5.55e-17. Both tilt orientations were 2 rad about object-local X.
Attachment metadata was unchanged while held, and both releases preserved the
preceding return pose. These numbers support endpoint consistency only.

Following the review, start events include full simulated observations and
attachment transforms, failed actions appear in step validation, run-level
events use null action IDs, and loss injection and detection are recorded on
the same tick. Those updates were locally retested. Alloy did not inspect the
repository or GUI and was not provided every tick record; it did not independently
verify the entire program, continuous attachment equations, evidence completeness,
or the stated regression-test results. Its review was of supplied numeric evidence.

## Unverified claims

No Baxter IK, joint limits, collisions, dynamics, stable contact, physical grasp
retention, calibrated perception, real liquid transfer or hardware safety is
established. Released objects remain frozen in this kinematic model. Near-zero
pose errors are expected for a deterministic idealized backend; they do not
predict physical accuracy. Physical deployment requires a feedback-driven
Baxter adapter and a separate hardware acceptance campaign.

No Alloy reports, missions or automations were created. No credentials or raw
recordings are included in Git.

## Separate control panel clarification

The browser now contains execution/planning/evidence controls only. Scene
rendering is exclusively in Rerun. New controls change object labels, intended
object target visibility and the tool trajectory guide without changing backend
observations. Thirteen regression tests pass, including a renderer-message test
for removal of stale target/path geometry and unchanged simulation state.
The updated control-only layout, checkbox state and a pickup action with
telemetry submission at 2.10 simulated seconds were exercised in the browser.
The live SDK viewer launch succeeded; visual pixel-level correctness of its
native window was not independently inspected. An .rrd was written, but this
environment did not provide the `rerun.dataframe` reader for field-level readback.

Alloy reviewed these supplied results in the same conversation and confirmed
the distinction between GUI/server control, SDK submission, recording readback
and actual viewer rendering. It did not inspect the UI or code itself. The
publisher reconciles the latest desired display flags and clears stale geometry
when flags change; rendering samples may be superseded, authoritative execution
evidence is not. Shutdown attempts a final terminal-state submission after the
publisher stops. No hardware readiness claim follows from these checks.
