# V9.1 — Validate Pose-to-Action Training and Optimisation

**Scope:** additive offline diagnostics, a safer historical P3 dataset option, a
CEM action-MPC revision, recorded-human-target evaluation, evolutionary teacher
examples, and an optional DAgger-like recovery-data loop.

**Unchanged:** `controller/retargeting/ocra_optimizer.py`, ROS body-module code,
UDP protocol, robot joint-command safety and `runtime.dry_run`.

**Safety:** Everything in this guide is OFFLINE. Do not enable experimental
motion on a physical Baxter. The kinematic surrogate has no collision,
contact, actuator dynamics, latency or Gazebo reset/step support.

## 1. Install (repository root)

Requires **V9 and the V9 dry-run test fix** already applied.

```bash
cd ~/ros_stuff/Baxter-Reborn
git apply --check ~/Downloads/baxter-pose-to-action-v9.1.patch
git apply ~/Downloads/baxter-pose-to-action-v9.1.patch
cd host_core
python -m unittest discover -s tests -p 'test_pose_to_action_v9*.py' -v
python -m unittest discover -s tests -p 'test_*.py' -q
```

The patch adds `policy.evolutionary_warm_start: false` to
`config/policy_controller.yaml`. You may enable it for benchmarking, but it
was not consistently better on the sampled recorded-target tests.

## 2. Recorded P1/P3/P4 experiments

If you already have these experiment directories under `host_core/data/experiments`,
skip extraction. Otherwise, from the repository root:

```bash
unzip -o ~/Downloads/OpenCV_2026-11-05_164318_diagnostics.zip \
  'data/experiments/*' -d host_core
unzip -o ~/Downloads/RealSense_2026-11-05_164458_diagnostics.zip \
  'data/experiments/*' -d host_core
cd host_core
```

For brevity, set shell variables (from `host_core`):

```bash
A=data/experiments/2026-11-05_164318
B=data/experiments/2026-11-05_164458
```

## 3. Audit training labels, TF/FK and target geometry

```bash
python -m learning.pose_to_action.audit \
  --config config/controller.yaml \
  --experiment "$A" --experiment "$B" \
  --limb both \
  --output data/learning/policies/v91_audit.json
```

The audit reports:

- FK elbow/wrist/hand position error relative to **measured P4 semantic TF**;
  end-effector rotation error; out-of-limit P4 samples and limit excess.
- Shoulder-relative P1 arm lengths, canonical target wrist coordinates,
  and alignment to earlier P4. **This is plausibility, not independent
  calibration of the human-to-robot mapping.**
- Causally joined historical P1/P3/P4 labels; action-clipping counts;
  whether the *commanded* P3 delta improves the configured model cost and
  the wrist-position error in a **counterfactual FK step**.

**P3 is a command, not the executed robot motion.** A cost decrease here does
not establish Gazebo tracking success or collision freedom.

### Optional: cleaner historical behaviour-cloning labels

The V9.1 dataset CLI now drops commands that exceed the action limit by
default, rather than silently training on clipped labels:

```bash
python -m learning.pose_to_action.dataset \
  --config config/controller.yaml \
  --experiment "$A" --experiment "$B" \
  --limb left \
  --output data/learning/policies/left_historical_clean.npz
```

`--keep-clipped-actions` explicitly reproduces V9's old behaviour.

## 4. Test CEM on held-out recorded HUMAN poses

The default `evaluate` command still supports FK-generated targets. For a
more relevant test, use actual P1 targets and measured P4 start states. The
`test` subset is the last ~15% of each recording after a 2-second purge.

```bash
python -m learning.pose_to_action.evaluate \
  --config config/controller.yaml \
  --policy-config config/policy_controller.yaml \
  --limb left --methods hold,evolutionary \
  --case-mode recorded --experiment "$A" --experiment "$B" \
  --recorded-split test --start-perturbation-rad 0.2 \
  --episodes 20 --steps 15 --seed 43 \
  --trajectory-output data/learning/policies/v91_left_trajectories.jsonl \
  --output data/learning/policies/v91_left_eval.json
```

Repeat with `--limb right` and distinct output names.

The evaluator applies the same model-space action acceptance gate as the
live adapter by default. `--raw-actions` disables this *offline* gate to
reproduce V9's unguarded comparison. Reports include acceptance fractions,
per-step policy latency, wrist-error percentiles and per-step trajectory logs.

**Start perturbations are synthetic joint changes** around recorded P4;
they are not measured robot motion.

## 5. Train a small evolutionary-guided neural policy

This uses **recorded human P1 targets** and **earlier P4 start states**.
Teacher labels are CEM actions independently checked for positive
model-cost and wrist-error reductions. No historical OCRA P3 labels are used.

```bash
python -m learning.pose_to_action.generate_teacher_data \
  --config config/controller.yaml \
  --policy-config config/policy_controller.yaml \
  --experiment "$A" --experiment "$B" \
  --limb left --recorded-split train \
  --stride 3 --max-cases 90 --rollout-steps 3 \
  --augmentations-per-case 2 --perturbation-rad 0.2 \
  --output data/learning/policies/left_teacher_v91.npz

python -m learning.pose_to_action.train_bc \
  --dataset data/learning/policies/left_teacher_v91.npz \
  --output data/learning/policies/left_teacher_v91.pt \
  --epochs 80 --batch-size 64
```

Repeat with `--limb right` and right-arm filenames. The `train` subset
excludes the `test` cases used in step 4. `train_bc` additionally uses its
own time-purged train/validation/test split **within that training subset**.

## 6. Optional recovery-data round (offline DAgger-like)

Use a *new* checkpoint as the student. The teacher labels the states that
student rollouts visit. `--offline-ungated-student` permits the student to
visit worsening states **only inside the offline kinematic surrogate**, so
recovery examples can be collected. Never use this mode to send commands.

```bash
python -m learning.pose_to_action.generate_teacher_data \
  --config config/controller.yaml \
  --policy-config config/policy_controller.yaml \
  --experiment "$A" --experiment "$B" \
  --limb left --recorded-split train \
  --stride 3 --max-cases 45 --rollout-steps 3 \
  --augmentations-per-case 2 --perturbation-rad 0.2 \
  --seed 55 \
  --student-checkpoint data/learning/policies/left_teacher_v91.pt \
  --offline-ungated-student \
  --output data/learning/policies/left_dagger_v91.npz

python -m learning.pose_to_action.merge_teacher_data \
  --input data/learning/policies/left_teacher_v91.npz \
  --input data/learning/policies/left_dagger_v91.npz \
  --output data/learning/policies/left_merged_v91.npz

python -m learning.pose_to_action.train_bc \
  --dataset data/learning/policies/left_merged_v91.npz \
  --output data/learning/policies/left_dagger_v91.pt \
  --epochs 80 --batch-size 64
```

Use the same experiment paths and order for both datasets. The merge utility
rejects mismatched robot fingerprints, limits, limbs or recording provenance.

## 7. Compare new checkpoints without changing the live defaults

```bash
cp config/policy_controller.yaml config/policy_controller_v91_trial.yaml
nano config/policy_controller_v91_trial.yaml
```

Edit only the trial file's paths, for example:

```yaml
policy:
  checkpoints:
    left: "../data/learning/policies/left_dagger_v91.pt"
    right: "../data/learning/policies/right_dagger_v91.pt"
```

Keep the other `policy` settings. Then:

```bash
python -m learning.pose_to_action.evaluate \
  --config config/controller.yaml \
  --policy-config config/policy_controller_v91_trial.yaml \
  --limb left --methods hold,neural,evolutionary \
  --case-mode recorded --experiment "$A" --experiment "$B" \
  --recorded-split test --start-perturbation-rad 0.2 \
  --episodes 20 --steps 15 --seed 43
```

**Do not replace the V9 neural checkpoints merely because training finishes.**
The first small V9.1 trial improved the left arm but regressed on the right.

## Validation snapshot (two V7 recordings, November 2026)

- FK mean wrist error against recorded P4 semantic TF: left 1.3–1.4 mm,
  right 2.3–2.5 mm, on sampled in-limit states. TF data may share the same
  geometric assumptions; this is not an independent URDF/dynamics check.
- Right P4 joint states outside configured limits: 119 (OpenCV) and 37
  (RealSense), typically a few milliradians beyond the limits.
- Historical P3 labels clipped at 0.06 rad: 261/422 and 507/793 left;
  251/437 and 499/754 right (right counts include malformed examples).
- 20 recorded-target, perturbed-start, 15-step surrogate episodes:

  | Controller | Left wrist mean | Right wrist mean |
  |---|---:|---:|
  | Hold | 11.32 cm | 12.14 cm |
  | V9 original neural (runtime gate) | 9.47 cm | 9.65 cm |
  | V9.1 CEM teacher + recovery-trained neural | 8.22 cm | 10.29 cm |
  | V9.1 CEM (cold start) | 5.61 cm | 4.98 cm |

- The first teacher/recovery experiment was **mixed**, not a demonstrated
  improvement on both arms. Optional checkpoints are experimental and are
  **not** activated by this patch.
- The CEM optimisation budget is 50 ms; measured p95 policy call time was
  around 52 ms. Warm start is available but did not consistently improve
  wrist error on these cases; therefore its default is **off**.
- 121 host tests: 120 passed, 1 skipped. No Gazebo runtime or physical Baxter
  motion was tested.

## Remaining work before any Gazebo motion

1. Verify P1 axis calibration with independent known-pose measurements.
2. Compare host FK against an independently configured Gazebo/URDF source.
3. Add collision/clearance penalties and an actual Gazebo reset/step bridge.
4. Test the live UDP P1/P4 pipeline in **dry run**, then review the traces.
5. Collect independent new human-motion sessions for final generalisation.

Do not modify or bypass OCRA or the existing command safety layers.
