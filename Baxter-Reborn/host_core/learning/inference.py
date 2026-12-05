"""Offline inference from P1 records to Baxter P2 desired joint positions.

This module does NOT connect to ROS, Gazebo, UDP, or the physical Baxter.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from learning.common import load_config, make_history, read_jsonl
from learning.model import RetargetingMLP


class RetargetingPredictor:
    """Causal model wrapper. One history buffer per limb."""

    def __init__(self, checkpoint_path: str | Path, config: dict):
        # weights_only avoids arbitrary unpickling when loading a trusted checkpoint.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.metadata = checkpoint["metadata"]
        if config["features"] != checkpoint["feature_settings"]:
            raise ValueError("Inference feature settings differ from training settings")
        if config["dataset"]["history_steps"] != self.metadata["history_steps"]:
            raise ValueError("History length differs from training")
        if config["dataset"]["maximum_history_gap_seconds"] != self.metadata["maximum_history_gap_seconds"]:
            raise ValueError("History gap differs from training")
        self.config = config
        self.stats = {key: tensor.detach().numpy() for key, tensor in checkpoint["statistics"].items()}
        self.model = RetargetingMLP(**checkpoint["model_args"])
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.history = {limb: collections.deque(maxlen=int(self.metadata["history_steps"]))
                        for limb in self.metadata["joint_spec"]["limbs"]}
        self.last_timestamp = {}
        self.lower = np.asarray(self.metadata["joint_spec"]["joint_lower"], dtype=np.float32)
        self.upper = np.asarray(self.metadata["joint_spec"]["joint_upper"], dtype=np.float32)

    def reset(self, limb: str | None = None):
        if limb is None:
            for history in self.history.values():
                history.clear()
            self.last_timestamp.clear()
        else:
            self.history[limb].clear()
            self.last_timestamp.pop(limb, None)

    def predict(self, p1_record: dict) -> dict | None:
        """Return None until enough valid history is available.

        Output is a desired joint target (P2 equivalent), NOT an executable P3
        command. A separate measured-state safety limiter is still required.
        """
        limb = p1_record["limb"]
        if limb not in self.history:
            raise ValueError(f"Unexpected limb {limb}")
        time = float(p1_record["source_timestamp"])
        previous = self.last_timestamp.get(limb)
        gap = float(self.config["dataset"]["maximum_history_gap_seconds"])
        if previous is not None and (time <= previous or time - previous > gap):
            self.reset(limb)
        self.last_timestamp[limb] = time
        if p1_record.get("valid") is not True or float(p1_record.get("confidence", -1)) < float(
            self.config["dataset"]["minimum_confidence"]
        ):
            self.reset(limb)
            return None
        self.history[limb].append(p1_record)
        if len(self.history[limb]) < int(self.metadata["history_steps"]):
            return None
        try:
            vector = make_history(list(self.history[limb]), self.config)
        except (ValueError, TypeError, KeyError):
            self.reset(limb)
            return None
        if len(vector) != self.metadata["feature_dim"]:
            raise ValueError("Feature dimension differs from training")
        vector = (vector - self.stats["x_mean"]) / self.stats["x_std"]
        with torch.inference_mode():
            output_normalised = self.model(torch.from_numpy(vector.astype(np.float32))[None]).numpy()[0]
        output = output_normalised * self.stats["y_std"] + self.stats["y_mean"]
        if not np.isfinite(output).all():
            raise ValueError("Network produced a nonfinite joint prediction")
        raw = output.copy()
        if self.config["inference"]["clamp_to_joint_limits"]:
            output = np.clip(output, self.lower, self.upper)
        suffixes = self.metadata["joint_spec"]["joint_suffixes"]
        return {"limb": limb, "source_sequence_id": p1_record["source_sequence_id"],
                "source_timestamp": time, "target_type": "desired_joint_positions_not_safe_to_publish",
                "desired_joint_positions": {f"{limb}_{suffix}": float(v) for suffix, v in zip(suffixes, output)},
                "joint_limit_clipped": bool(np.any(np.abs(output - raw) > 1e-7))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--p1", required=True, help="Path to controller_input.jsonl")
    parser.add_argument("--checkpoint", help="Override configured checkpoint path")
    parser.add_argument("--output", help="Override configured output JSONL path")
    args = parser.parse_args()
    config = load_config(args.config)
    predictor = RetargetingPredictor(args.checkpoint or config["training"]["checkpoint_path"], config)
    output_path = Path(args.output or config["inference"]["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    predicted = 0
    with output_path.open("w", encoding="utf-8") as stream:
        # For a recorded file, chronological ordering is important for each arm.
        for record in read_jsonl(args.p1):
            total += 1
            result = predictor.predict(record)
            if result is not None:
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                predicted += 1
    print(f"Predicted {predicted}/{total} P1 frames; offline output: {output_path}")
    print("No commands were transmitted to Gazebo or Baxter.")


if __name__ == "__main__":
    main()
