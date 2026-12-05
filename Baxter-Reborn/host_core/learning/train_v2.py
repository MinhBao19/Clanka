"""Train the historical joint-conditioned residual network offline.

Run from host_core:
    python -m learning.train_v2 --config config/learning_v2.yaml

Reads the existing V2 NPZ data. No ROS/Gazebo/Baxter connection is used.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from learning.common import write_json
from learning.dataset_v2 import load_v2_config
from learning.model_v2 import HistoricalResidualMLP, position_limit_penalty


def validate_training_config(config: dict) -> None:
    for section in ("model", "training", "evaluation"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"V2 config requires {section} section")
    for key in ("epochs", "batch_size", "early_stopping_patience"):
        if int(config["training"][key]) < 1:
            raise ValueError(f"training.{key} must be positive")
    for key in ("learning_rate", "target_std_floor_rad"):
        if not 0 < float(config["training"][key]) < float("inf"):
            raise ValueError(f"training.{key} must be positive finite")
    for key in ("weight_decay", "joint_limit_loss_weight"):
        value = float(config["training"][key])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"training.{key} must be finite, nonnegative")


def load_stats(root: Path, minimum_target_std: float) -> dict[str, np.ndarray]:
    with np.load(root / "normalisation.npz") as npz:
        stats = {key: np.asarray(npz[key], dtype=np.float32).copy() for key in npz.files}
    # The original dataset saves y_std with a 1e-5 floor. This larger floor
    # avoids massive relative penalties on a joint whose residual is static.
    stats["y_scale"] = np.maximum(stats["y_std"], minimum_target_std)
    return stats


def load_split(root: Path, name: str, stats: dict) -> TensorDataset:
    with np.load(root / f"{name}.npz", allow_pickle=False) as npz:
        x = np.asarray(npz["x"], dtype=np.float32)
        y = np.asarray(npz["y"], dtype=np.float32)
        reference = np.asarray(npz["q_reference"], dtype=np.float32)
        absolute = np.asarray(npz["y_absolute"], dtype=np.float32)
    if x.ndim != 2 or y.ndim != 2 or reference.shape != y.shape or absolute.shape != y.shape:
        raise ValueError(f"Malformed V2 {name} split")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Nonfinite V2 {name} data")
    if not np.allclose(reference + y, absolute, atol=3e-5):
        raise ValueError(f"{name}: residual target and P2 reference are inconsistent")
    normal_x = (x - stats["x_mean"]) / stats["x_std"]
    normal_y = (y - stats["y_mean"]) / stats["y_scale"]
    return TensorDataset(*(torch.from_numpy(a.astype(np.float32))
                           for a in (normal_x, normal_y, reference, absolute)))


def physical_positions(output_normalised: torch.Tensor, references: torch.Tensor,
                       mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return references + output_normalised * scale + mean


def train(config: dict) -> dict:
    validate_training_config(config)
    c = config["training"]
    root = Path(config["dataset"]["output_directory"])
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if str(metadata.get("schema_version")) != "2.0":
        raise ValueError("Expected V2 dataset; V1 datasets are not compatible")
    if config["features"] != metadata["features"]:
        raise ValueError("Feature settings differ from those used to build the V2 dataset")
    for name in ("history_steps", "joint_history_steps"):
        if int(config["dataset"][name]) != int(metadata[name]):
            raise ValueError(f"V2 {name} differs from the built dataset")
    stats = load_stats(root, float(c["target_std_floor_rad"]))
    seed = int(config["dataset"]["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    device = torch.device(c["device"])
    tr_set = load_split(root, "train", stats)
    val_set = load_split(root, "validation", stats)
    train_loader = DataLoader(tr_set, batch_size=int(c["batch_size"]), shuffle=True)
    validation_loader = DataLoader(val_set, batch_size=int(c["batch_size"]), shuffle=False)
    model_args = {"input_dim": int(metadata["feature_dim"]),
                  "output_dim": int(metadata["target_dim"]),
                  "hidden_dimensions": list(config["model"]["hidden_dimensions"]),
                  "dropout": float(config["model"]["dropout"]),
                  "activation": str(config["model"]["activation"])}
    model = HistoricalResidualMLP(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(c["learning_rate"]),
                                  weight_decay=float(c["weight_decay"]))
    criterion = nn.SmoothL1Loss(beta=float(c["huber_beta"]))
    spec = metadata["joint_spec"]
    lower = torch.tensor(spec["joint_lower"], dtype=torch.float32, device=device)
    upper = torch.tensor(spec["joint_upper"], dtype=torch.float32, device=device)
    if len(lower) != model_args["output_dim"] or not torch.all(upper > lower):
        raise ValueError("Invalid joint specification in dataset metadata")
    mean = torch.tensor(stats["y_mean"], dtype=torch.float32, device=device)
    scale = torch.tensor(stats["y_scale"], dtype=torch.float32, device=device)
    best_score, best_epoch, best_state = float("inf"), None, None
    stale, epochs = 0, []
    for epoch in range(1, int(c["epochs"]) + 1):
        model.train()
        total_train, total_violation = 0.0, 0.0
        for x, y, reference, _ in train_loader:
            x, y, reference = x.to(device), y.to(device), reference.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(x)
            desired = physical_positions(output, reference, mean, scale)
            bound_penalty = position_limit_penalty(desired, lower, upper)
            loss = criterion(output, y) + float(c["joint_limit_loss_weight"]) * bound_penalty
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(c["gradient_clip_norm"]))
            optimizer.step()
            total_train += float(loss.item()) * len(x)
            total_violation += float(bound_penalty.item()) * len(x)
        model.eval()
        val_sse, val_absolute, val_elements = 0.0, 0.0, 0
        with torch.inference_mode():
            for x, _, reference, target in validation_loader:
                x, reference, target = x.to(device), reference.to(device), target.to(device)
                raw = physical_positions(model(x), reference, mean, scale)
                prediction = torch.minimum(torch.maximum(raw, lower), upper)
                difference = prediction - target
                val_sse += float(difference.square().sum().item())
                val_absolute += float(difference.abs().sum().item())
                val_elements += difference.numel()
        val_rmse = (val_sse / val_elements) ** 0.5
        val_mae = val_absolute / val_elements
        row = {"epoch": epoch, "train_loss": total_train / len(tr_set),
               "train_limit_penalty": total_violation / len(tr_set),
               "validation_rmse_rad": val_rmse, "validation_mae_rad": val_mae}
        epochs.append(row)
        if val_rmse < best_score - 1e-7:
            best_score, best_epoch = val_rmse, epoch
            best_state, stale = copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d}: train={row['train_loss']:.6f} "
                  f"val RMSE={val_rmse:.6f} rad val MAE={val_mae:.6f} rad "
                  f"best RMSE={best_score:.6f} rad")
        if stale >= int(c["early_stopping_patience"]):
            print(f"Early stopping at epoch {epoch}")
            break
    model.load_state_dict(best_state)
    checkpoint = Path(c["checkpoint_path"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema_version": "2.0", "model_state": model.cpu().state_dict(),
                "model_args": model_args,
                "statistics": {key: torch.from_numpy(value.copy()) for key, value in stats.items()},
                "metadata": metadata, "feature_settings": config["features"],
                "best_epoch": best_epoch, "best_validation_rmse_rad": best_score}, checkpoint)
    write_json(c["history_path"], {"best_epoch": best_epoch,
                                   "best_validation_rmse_rad": best_score,
                                   "epoch_history": epochs, "checkpoint_path": str(checkpoint)})
    print(f"Saved V2 checkpoint: {checkpoint} (epoch {best_epoch})")
    print("Offline supervised learning only; no commands were transmitted.")
    return {"best_epoch": best_epoch, "validation_rmse_rad": best_score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(load_v2_config(args.config))


if __name__ == "__main__":
    main()
