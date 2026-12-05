"""Stateless MLP over a short, causal history of preprocessed human poses."""
from __future__ import annotations

import torch
from torch import nn


class RetargetingMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dimensions: list[int],
                 dropout: float, activation: str):
        super().__init__()
        activations = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
        if activation not in activations:
            raise ValueError(f"Unsupported activation: {activation}")
        if not 0 <= dropout < 1 or any(v < 1 for v in hidden_dimensions):
            raise ValueError("Invalid model architecture")
        layers = []
        width = input_dim
        for units in hidden_dimensions:
            layers.extend([nn.Linear(width, units), activations[activation]()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            width = units
        layers.append(nn.Linear(width, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
