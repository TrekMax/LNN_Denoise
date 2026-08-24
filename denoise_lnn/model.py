"""RNNoise-feature MLP used by the denoising demo."""

from __future__ import annotations

import torch
from torch import nn


INPUT_DIM = 42
HIDDEN_DIM = 256
OUTPUT_DIM = 22


class DenoiseMLP(nn.Module):
    """Estimate 22 Bark-band gain logits from 42 handcrafted features.

    Sigmoid intentionally stays outside ``forward``. Linger/Thinker exports
    quantized logits, while both training and runtime apply sigmoid after
    dequantization, keeping training and deployment post-processing aligned.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        output_dim: int = OUTPUT_DIM,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim, output_dim, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.relu1(self.fc1(features))
        hidden = self.relu2(self.fc2(hidden))
        return self.fc3(hidden)

    def predict_gains(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self(features))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
