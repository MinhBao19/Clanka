"""Train P1->P2 supervised retargeting; no robot connection."""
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

from learning.common import load_config, write_json
from learning.model import RetargetingMLP


def load_split(root: Path, name: str, stats: dict):
    data = np.load(root / f"{name}.npz")
    x = (data["x"] - stats["x_mean"]) / stats["x_std"]
    y = (data["y"] - stats["y_mean"]) / stats["y_std"]
    return TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32)))


def train(config: dict) -> dict:
    c = config["training"]
    root = Path(config["dataset"]["output_directory"])
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    with np.load(root / "normalisation.npz") as f:
        stats = {name: f[name].copy() for name in f.files}
    seed = int(config["dataset"]["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    device = torch.device(c["device"])
    train_set = load_split(root, "train", stats)
    validation_set = load_split(root, "validation", stats)
    train_loader = DataLoader(train_set, batch_size=int(c["batch_size"]), shuffle=True)
    val_loader = DataLoader(validation_set, batch_size=int(c["batch_size"]), shuffle=False)
    model_args = {"input_dim": metadata["feature_dim"], "output_dim": metadata["target_dim"],
                  "hidden_dimensions": list(config["model"]["hidden_dimensions"]),
                  "dropout": float(config["model"]["dropout"]), "activation": config["model"]["activation"]}
    model = RetargetingMLP(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(c["learning_rate"]),
                                  weight_decay=float(c["weight_decay"]))
    criterion = nn.SmoothL1Loss(beta=float(c["huber_beta"]))
    best_loss = float("inf")
    best_state = None
    best_epoch = None
    stale = 0
    history = []
    for epoch in range(1, int(c["epochs"]) + 1):
        model.train()
        total_train = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_train += float(loss.item()) * len(x)
        model.eval()
        total_val = 0.0
        with torch.inference_mode():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                total_val += float(criterion(model(x), y).item()) * len(x)
        train_loss = total_train / len(train_set)
        validation_loss = total_val / len(validation_set)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss})
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d}: train={train_loss:.6f} val={validation_loss:.6f} best={best_loss:.6f}")
        if stale >= int(c["early_stopping_patience"]):
            print(f"Early stopping at epoch {epoch}")
            break
    model.load_state_dict(best_state)
    checkpoint_path = Path(c["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.cpu().state_dict(), "model_args": model_args,
                "statistics": {k: torch.from_numpy(v.astype(np.float32)) for k, v in stats.items()},
                "metadata": metadata, "best_epoch": best_epoch, "best_validation_loss": best_loss,
                "feature_settings": config["features"]}, checkpoint_path)
    write_json(c["history_path"], {"best_epoch": best_epoch, "best_validation_loss": best_loss,
                                   "epoch_history": history, "checkpoint_path": str(checkpoint_path)})
    print(f"Saved model: {checkpoint_path} (best epoch {best_epoch})")
    return {"best_epoch": best_epoch, "validation_loss": best_loss}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
