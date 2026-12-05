"""Offline teacher-forced V2 test evaluation with residual baselines.

Run from host_core:
    python -m learning.evaluate_v2 --config config/learning_v2.yaml

P3 histories come from the original OCRA recording. The output is not a
closed-loop ML rollout, or evidence of better Gazebo tracking.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from learning.common import write_json
from learning.dataset_v2 import load_v2_config
from learning.model_v2 import HistoricalResidualMLP


def score(prediction: np.ndarray, target: np.ndarray, suffixes: list[str]) -> dict:
    difference = prediction - target
    return {"rmse_rad": float(np.sqrt(np.mean(difference ** 2))),
            "mae_rad": float(np.mean(np.abs(difference))),
            "per_joint_rmse_rad": {name: float(np.sqrt(np.mean(difference[:, j] ** 2)))
                                   for j, name in enumerate(suffixes)}}


def evaluate(config: dict) -> dict:
    root = Path(config["dataset"]["output_directory"])
    checkpoint_path = Path(config["training"]["checkpoint_path"])
    # Only open checkpoints created by this project's own training script.
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if str(saved.get("schema_version")) != "2.0":
        raise ValueError("This is not a V2 checkpoint")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if saved["metadata"]["source_experiments"] != metadata["source_experiments"] or \
            saved["metadata"]["feature_dim"] != metadata["feature_dim"] or \
            saved["metadata"]["samples_per_split"] != metadata["samples_per_split"]:
        raise ValueError("Checkpoint and dataset metadata disagree. Retrain V2 on this dataset.")
    if saved["feature_settings"] != config["features"]:
        raise ValueError("Feature settings do not match trained checkpoint")
    stats = {key: tensor.detach().cpu().numpy() for key, tensor in saved["statistics"].items()}
    with np.load(root / "train.npz", allow_pickle=False) as npz:
        train_x, train_y = npz["x"].copy(), npz["y"].copy()
        train_limb = npz["limb"].astype(str)
    with np.load(root / "test.npz", allow_pickle=False) as npz:
        test_x, reference = npz["x"].copy(), npz["q_reference"].copy()
        target, test_limb = npz["y_absolute"].copy(), npz["limb"].astype(str)
        test_time, test_experiment = npz["time"].copy(), npz["experiment"].astype(str)
    model = HistoricalResidualMLP(**saved["model_args"])
    model.load_state_dict(saved["model_state"])
    model.eval()
    x_norm = (test_x - stats["x_mean"]) / stats["x_std"]
    with torch.inference_mode():
        pred_norm = model(torch.from_numpy(x_norm.astype(np.float32))).numpy()
    raw_prediction = reference + pred_norm * stats["y_scale"] + stats["y_mean"]
    spec = metadata["joint_spec"]
    lower, upper = np.asarray(spec["joint_lower"], dtype=np.float32), np.asarray(spec["joint_upper"], dtype=np.float32)
    prediction = np.clip(raw_prediction, lower, upper)
    copy_previous = reference.copy()
    mean_residual = np.zeros_like(target)
    nearest_residual = np.zeros_like(target)
    train_normalised = (train_x - stats["x_mean"]) / stats["x_std"]
    for limb in sorted(set(test_limb)):
        train_mask, test_mask = train_limb == limb, test_limb == limb
        if not np.any(train_mask):
            raise ValueError(f"No training samples for {limb}")
        mean_residual[test_mask] = reference[test_mask] + train_y[train_mask].mean(axis=0)
        tr_x, tr_y = train_normalised[train_mask], train_y[train_mask]
        for i in np.flatnonzero(test_mask):
            distances = np.sum((tr_x - x_norm[i]) ** 2, axis=1)
            nearest_residual[i] = reference[i] + tr_y[int(np.argmin(distances))]
    mean_residual = np.clip(mean_residual, lower, upper)
    nearest_residual = np.clip(nearest_residual, lower, upper)
    suffixes = spec["joint_suffixes"]
    comparisons = {"v2_historical_residual_nn": prediction, "copy_previous_p3": copy_previous,
                   "training_limb_mean_residual": mean_residual,
                   "nearest_neighbour_v2_features": nearest_residual}
    report = {"task": "Historical P1 + preceding P3 -> OCRA desired P2",
              "split_method": metadata["split_method"], "samples": len(target),
              "overall": {name: score(array, target, suffixes) for name, array in comparisons.items()},
              "per_limb": {limb: {name: score(array[test_limb == limb], target[test_limb == limb], suffixes)
                                  for name, array in comparisons.items()}
                           for limb in sorted(set(test_limb))},
              "raw_position_limit_violation_fraction": float(np.mean(np.any(
                  (raw_prediction < lower) | (raw_prediction > upper), axis=1))),
              "limit_clipped_fraction": float(np.mean(np.any(np.abs(raw_prediction - prediction) > 1e-7, axis=1))),
              "checkpoint_best_epoch": saved["best_epoch"],
              "limitations": ["Teacher-forced previous P3 commands from OCRA: not recursive NN history.",
                              "P2 labels are OCRA targets, not physically safe P3 commands.",
                              "Only joint POSITION limits are checked here; velocity, acceleration, jerk, collision avoidance and P4 require future stages.",
                              "One-recording chronological split does not establish cross-experiment generalisation."]}
    out = Path(config["evaluation"]["output_directory"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", report)
    np.savez_compressed(out / "test_predictions.npz", prediction=prediction, teacher=target,
                        raw_prediction=raw_prediction, copy_previous_p3=copy_previous,
                        training_limb_mean_residual=mean_residual,
                        nearest_neighbour_v2_features=nearest_residual,
                        q_reference=reference, limb=test_limb,
                        time=test_time, experiment=test_experiment)
    print(f"V2 held-out test: {len(target)} samples")
    for name, values in report["overall"].items():
        print(f"  {name}: RMSE={values['rmse_rad']:.6f} rad MAE={values['mae_rad']:.6f} rad")
    for limb, values in report["per_limb"].items():
        print(f"  {limb}: NN RMSE={values['v2_historical_residual_nn']['rmse_rad']:.6f} rad")
    print(f"Prediction clipping fraction: {report['limit_clipped_fraction']:.2%}")
    print(f"Saved offline results: {out}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    evaluate(load_v2_config(args.config))


if __name__ == "__main__":
    main()
