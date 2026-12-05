"""Inspect V2 split shift, wrist errors and joint-limit violations offline.

From host_core:
    python -m learning.diagnose_v2
    python -m learning.diagnose_v2 --dataset data/learning/datasets_v2 \
        --evaluation data/learning/evaluation_v2

This script reads existing datasets/evaluations only. It does not train or publish commands.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASELINES = (
    ("V2 NN", "prediction"),
    ("Copy P3", "copy_previous_p3"),
    ("Mean residual", "training_limb_mean_residual"),
    ("Nearest neighbour", "nearest_neighbour_v2_features"),
)


def _rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error, dtype=np.float64))))


def _mae(error: np.ndarray) -> float:
    return float(np.mean(np.abs(error)))


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    with np.load(path, allow_pickle=False) as contents:
        return {key: contents[key].copy() for key in contents.files}


def _line(title: str) -> None:
    print(f"\n{'=' * 16} {title} {'=' * 16}")


def diagnose(dataset: Path, evaluation: Path) -> None:
    meta = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    spec = meta["joint_spec"]
    names = spec["joint_suffixes"]
    lower = np.asarray(spec["joint_lower"], dtype=np.float64)
    upper = np.asarray(spec["joint_upper"], dtype=np.float64)
    splits = {name: _load_npz(dataset / f"{name}.npz")
              for name in ("train", "validation", "test")}
    norm = _load_npz(dataset / "normalisation.npz")
    preds = _load_npz(evaluation / "test_predictions.npz")
    ground = np.asarray(splits["test"]["y_absolute"], dtype=np.float64)
    n, joints = ground.shape
    if (joints != len(names) or np.asarray(preds["teacher"]).shape != ground.shape or
            not np.allclose(preds["teacher"], ground, rtol=1e-5, atol=1e-5)):
        raise ValueError("Evaluation results do not match current V2 test targets; reevaluate V2.")
    if not np.allclose(preds["q_reference"], splits["test"]["q_reference"], atol=1e-5):
        raise ValueError("Evaluation P3 references differ from current test dataset; reevaluate.")
    if not np.array_equal(preds["limb"].astype(str), splits["test"]["limb"].astype(str)):
        raise ValueError("Evaluation limb ordering differs from test dataset; reevaluate.")

    _line("SPLIT DISTRIBUTIONS")
    print("Split        Limb      Samples     Delta RMSE  Delta median |q|  90th % |q|  >0.5 rad entries")
    for split_name, split in splits.items():
        delta = np.asarray(split["y"], dtype=np.float64)
        limbs = split["limb"].astype(str)
        for limb in ("left", "right"):
            mask = limbs == limb
            if not np.any(mask):
                continue
            subset = delta[mask]
            norms = np.linalg.norm(subset, axis=1)
            print(f"{split_name:<12} {limb:<8} {mask.sum():>6}     {_rmse(subset):>10.4f} "
                  f" {np.median(norms):>15.4f} {np.quantile(norms, 0.9):>12.4f} "
                  f"{np.mean(np.abs(subset) > 0.5):>12.1%}")

    _line("RESIDUAL DISTRIBUTION BY JOINT")
    print(f"{'Joint':<6} {'Train mean':>11} {'Train std':>11} {'Val mean':>11} "
          f"{'Val std':>11} {'Test mean':>11} {'Test std':>11}")
    for j, name in enumerate(names):
        chunks = [splits[part]["y"][:, j] for part in ("train", "validation", "test")]
        vals = [(float(np.mean(c)), float(np.std(c))) for c in chunks]
        print(f"{name:<6} " + " ".join(f"{avg:>11.4f} {sd:>11.4f}" for avg, sd in vals))

    _line("FEATURE DISTRIBUTION SHIFT")
    xmean = np.asarray(norm["x_mean"], dtype=np.float64)
    xstd = np.maximum(np.asarray(norm["x_std"], dtype=np.float64), 1e-5)
    for part in ("train", "validation", "test"):
        z = np.abs((splits[part]["x"] - xmean) / xstd)
        print(f"{part:<12} max |z|={np.max(z):.1f}, "
              f"entries >5σ={np.mean(z > 5):.2%}, "
              f"samples with any >5σ={np.mean(np.any(z > 5, axis=1)):.2%}")
    print("Large values may indicate unseen poses or unstable low-variance input features.")

    _line("TEST MODEL PERFORMANCE")
    print(f"{'Model':<20} {'RMSE':>10} {'MAE':>10} {'P90 |error|':>14} {'P99 |error|':>14}")
    for label, field in BASELINES:
        error = np.asarray(preds[field], dtype=np.float64) - ground
        print(f"{label:<20} {_rmse(error):>10.4f} {_mae(error):>10.4f} "
              f"{np.quantile(np.abs(error), .90):>14.4f} "
              f"{np.quantile(np.abs(error), .99):>14.4f}")
    for limb in ("left", "right"):
        limb_mask = splits["test"]["limb"].astype(str) == limb
        if not limb_mask.any():
            continue
        print(f"\n{limb.upper()} ({limb_mask.sum()} samples):")
        for label, field in BASELINES:
            error = np.asarray(preds[field], dtype=np.float64)[limb_mask] - ground[limb_mask]
            print(f"  {label:<19} RMSE={_rmse(error):.4f}, MAE={_mae(error):.4f}")

    _line("JOINT ERROR CONTRIBUTIONS: TEST")
    print(f"{'Joint':<6} {'V2 RMSE':>10} {'Copy RMSE':>11} {'Nearest RMSE':>14} "
          f"{'V2 SSE %':>11} {'Clipped %':>11}")
    raw = np.asarray(preds["raw_prediction"], dtype=np.float64)
    clipped = np.asarray(preds["prediction"], dtype=np.float64)
    clips = np.abs(raw - clipped) > 1e-7
    squared = np.square(clipped - ground)
    total_sse = float(np.sum(squared))
    for j, name in enumerate(names):
        nn = clipped[:, j] - ground[:, j]
        copy = np.asarray(preds["copy_previous_p3"], dtype=np.float64)[:, j] - ground[:, j]
        knn = np.asarray(preds["nearest_neighbour_v2_features"], dtype=np.float64)[:, j] - ground[:, j]
        share = float(np.sum(squared[:, j]) / total_sse) if total_sse else 0.0
        print(f"{name:<6} {_rmse(nn):>10.4f} {_rmse(copy):>11.4f} {_rmse(knn):>14.4f} "
              f"{share:>10.1%} {np.mean(clips[:, j]):>10.1%}")

    _line("LIMIT CLIPPING")
    bad = np.any(clips, axis=1)
    over = np.maximum(raw - upper, 0.0) + np.maximum(lower - raw, 0.0)
    print(f"Samples with any clipping: {np.sum(bad)}/{n} ({np.mean(bad):.2%})")
    if np.any(bad):
        print(f"Mean violation over clipped joint entries: {np.mean(over[clips]):.4f} rad")
        print(f"Maximum violation: {np.max(over):.4f} rad")
        print(f"V2 RMSE on clipped samples: {_rmse(clipped[bad] - ground[bad]):.4f} rad")
        if np.any(~bad):
            print(f"V2 RMSE on unclipped samples: {_rmse(clipped[~bad] - ground[~bad]):.4f} rad")
        print(f"Raw (before clipping) RMSE: {_rmse(raw - ground):.4f} rad")

    _line("LARGEST TEST ERRORS")
    sample_rmse = np.sqrt(np.mean(np.square(clipped - ground), axis=1))
    times = splits["test"]["time"]
    limbs = splits["test"]["limb"].astype(str)
    print("Top 8 frames by V2 joint-space RMSE, ordered worst first:")
    for idx in np.argsort(sample_rmse)[-8:][::-1]:
        worst_joint = int(np.argmax(np.abs(clipped[idx] - ground[idx])))
        print(f" index={idx:>4} limb={limbs[idx]:<5} time={times[idx]:.3f} "
              f"RMSE={sample_rmse[idx]:.4f} rad "
              f"worst_joint={names[worst_joint]} "
              f"error={clipped[idx, worst_joint] - ground[idx, worst_joint]:+.4f} rad "
              f"clipped={bool(bad[idx])}")
    print("\nOffline teacher-forced P3 evaluation only, not a live controller assessment.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/learning/datasets_v2"))
    parser.add_argument("--evaluation", type=Path, default=Path("data/learning/evaluation_v2"))
    args = parser.parse_args()
    diagnose(args.dataset, args.evaluation)


if __name__ == "__main__":
    main()
