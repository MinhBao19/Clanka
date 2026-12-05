"""Offline historical residual P1 + past P3 -> OCRA P2 model.

The network estimates a seven-joint residual relative to the last published
P3 command. It does NOT generate commands that are safe to publish.
"""
from __future__ import annotations

import torch
from torch import nn


class HistoricalResidualMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dimensions: list[int],
                 dropout: float, activation: str):
        super().__init__()
        choices = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
        if activation not in choices:
            raise ValueError(f"Unsupported activation: {activation}")
        if input_dim < 1 or output_dim < 1 or not hidden_dimensions:
            raise ValueError("Invalid input/output/hidden dimension")
        if not 0 <= dropout < 1 or any(int(v) < 1 for v in hidden_dimensions):
            raise ValueError("Invalid model architecture")
        layers = []
        last = input_dim
        for units in hidden_dimensions:
            layers.extend([nn.Linear(last, int(units)), choices[activation]()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = int(units)
        layers.append(nn.Linear(last, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return NORMALISED joint residuals; caller handles units/limits."""
        return self.network(x)


def position_limit_penalty(q: torch.Tensor, lower: torch.Tensor,
                           upper: torch.Tensor) -> torch.Tensor:
    """Differentiable soft limit penalty, scaled by each joint's range."""
    span = (upper - lower).clamp_min(1e-6)
    lower_violation = torch.relu((lower - q) / span)
    upper_violation = torch.relu((q - upper) / span)
    return (lower_violation.square() + upper_violation.square()).mean()
