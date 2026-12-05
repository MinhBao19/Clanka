"""Evaluate predicted P2 joint targets against held-out OCRA desired positions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from learning.common import load_config, write_json
from learning.inference import RetargetingPredictor


def evaluate(config: dict):
    root = Path(config["dataset"]["output_directory"])
    with np.load(root / "test.npz") as samples:
        x = samples["x"].copy()
        labels = samples["y"].copy()
        limbs = samples["limb"].astype(str).copy()
        times = samples["time"].copy()
        experiments = samples["experiment"].astype(str).copy()
    predictor = RetargetingPredictor(config["training"]["checkpoint_path"], config)
    norm = predictor.stats
    with torch.inference_mode():
        prediction_norm = predictor.model(torch.from_numpy(((x - norm["x_mean"]) / norm["x_std"]).astype(np.float32))).numpy()
    prediction_raw = prediction_norm * norm["y_std"] + norm["y_mean"]
    if not np.isfinite(prediction_raw).all():
        raise ValueError("Nonfinite model outputs")
    predictions = np.clip(prediction_raw, predictor.lower, predictor.upper) if config["inference"]["clamp_to_joint_limits"] else prediction_raw
    # Simple baselines expose whether a small supervised network truly learns
    # useful P1->P2 behaviour. Both use ONLY the training partition.
    with np.load(root / "train.npz") as training_data:
        train_x = training_data["x"].copy()
        train_y = training_data["y"].copy()
        train_limbs = training_data["limb"].astype(str).copy()
    mean_baseline = np.empty_like(labels)
    nearest_baseline = np.empty_like(labels)
    train_x_normalised = (train_x - norm["x_mean"]) / norm["x_std"]
    test_x_normalised = (x - norm["x_mean"]) / norm["x_std"]
    for limb in sorted(set(limbs)):
        tr = train_limbs == limb
        te = limbs == limb
        if not np.any(tr):
            raise ValueError(f"No training samples for {limb}")
        mean_baseline[te] = np.mean(train_y[tr], axis=0)
        reference_x = train_x_normalised[tr]
        reference_y = train_y[tr]
        for test_index in np.flatnonzero(te):
            distance = np.square(reference_x - test_x_normalised[test_index]).sum(axis=1)
            nearest_baseline[test_index] = reference_y[int(np.argmin(distance))]
    errors = predictions - labels
    suffixes = predictor.metadata["joint_spec"]["joint_suffixes"]

    def scores(mask):
        residual = errors[mask]
        return {"samples": len(residual), "joint_rmse_rad": {suffix: float(np.sqrt(np.mean(residual[:, j] ** 2)))
                 for j, suffix in enumerate(suffixes)},
                "joint_mae_rad": {suffix: float(np.mean(np.abs(residual[:, j])))
                 for j, suffix in enumerate(suffixes)},
                "rmse_rad": float(np.sqrt(np.mean(residual ** 2))),
                "mae_rad": float(np.mean(np.abs(residual)))}

    def baseline_score(output):
        difference = output - labels
        return {"rmse_rad": float(np.sqrt(np.mean(difference ** 2))),
                "mae_rad": float(np.mean(np.abs(difference)))}

    result = {"baselines": {"training_limb_mean": baseline_score(mean_baseline),
                            "nearest_neighbour_p1": baseline_score(nearest_baseline)},
              "task": "P1 human pose to P2 OCRA retargeting", "split_method": predictor.metadata["split_method"],
              "overall": scores(np.ones(len(labels), dtype=bool)),
              "per_limb": {limb: scores(limbs == limb) for limb in sorted(set(limbs))},
              "clipped_fraction": float(np.mean(np.any(np.abs(prediction_raw - predictions) > 1e-7, axis=1))),
              "limitations": ["The target is OCRA's desired P2 pose, not measured P4 or safe-to-send P3 commands.",
                              "One-experiment chronological evaluation does not measure independent-trajectory generalisation.",
                              "This evaluation uses offline P1 windows, not closed-loop Gazebo execution."]}
    out = Path(config["evaluation"]["output_directory"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", result)
    np.savez_compressed(out / "test_predictions.npz", prediction=predictions, teacher=labels,
                        nearest_neighbour=nearest_baseline, limb_mean=mean_baseline,
                        limb=limbs, time=times, experiment=experiments)
    if config["evaluation"]["create_plots"]:
        for limb in sorted(set(limbs)):
            indexes = np.flatnonzero(limbs == limb)
            # Sort by experiment/time to avoid connecting disjoint samples arbitrarily.
            order = sorted(indexes, key=lambda i: (experiments[i], times[i]))
            fig, axes = plt.subplots(7, 1, figsize=(12, 13), sharex=True)
            for j, (axis, suffix) in enumerate(zip(axes, suffixes)):
                axis.plot(range(len(order)), labels[order, j], label="OCRA desired P2", linewidth=1.4)
                axis.plot(range(len(order)), predictions[order, j], label="ML predicted P2", linewidth=1.0, alpha=0.75)
                axis.set_ylabel(f"{limb}_{suffix}\nrad")
                axis.grid(alpha=0.3)
                if j == 0:
                    axis.legend(loc="upper right")
            axes[-1].set_xlabel("Held-out sample index (sorted chronologically)")
            fig.suptitle(f"P1 → P2 supervised retargeting: {limb} arm")
            fig.tight_layout()
            fig.savefig(out / f"{limb}_joint_targets.png", dpi=150)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(suffixes, [result["overall"]["joint_rmse_rad"][s] for s in suffixes])
        ax.set_title("P1 → P2 test error by joint")
        ax.set_ylabel("RMSE (rad)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "per_joint_rmse.png", dpi=150)
        plt.close(fig)
        history_path = Path(config["training"]["history_path"])
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))["epoch_history"]
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="Training")
            ax.plot([r["epoch"] for r in history], [r["validation_loss"] for r in history], label="Validation")
            ax.set(xlabel="Epoch", ylabel="Normalised Huber loss", title="P1 → P2 learning curves")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out / "training_history.png", dpi=150)
            plt.close(fig)
    print(f"Test NN: RMSE={result['overall']['rmse_rad']:.6f} rad, MAE={result['overall']['mae_rad']:.6f} rad")
    for name, value in result["baselines"].items():
        print(f"  {name}: RMSE={value['rmse_rad']:.6f} rad, MAE={value['mae_rad']:.6f} rad")
    for limb, value in result["per_limb"].items():
        print(f"  {limb}: RMSE={value['rmse_rad']:.6f}, MAE={value['mae_rad']:.6f} rad")
    print(f"Offline P2 evaluation saved: {out}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    evaluate(load_config(args.config))


if __name__ == "__main__":
    main()
