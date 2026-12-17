"""Independent neural scorer for explicit memory-retention feedback."""
import torch
from torch import nn

from genesis.moral.features import MORAL_FEATURE_COUNT

MORAL_MODEL_FORMAT_VERSION = 1
MORAL_MODEL_VERSION = "moral_priority_v1"
MORAL_HIDDEN_SIZE = 16


class MoralPriorityNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(MORAL_FEATURE_COUNT, MORAL_HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(MORAL_HIDDEN_SIZE, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if (
            features.ndim != 2
            or features.shape[1] != MORAL_FEATURE_COUNT
            or features.dtype != torch.float32
        ):
            raise ValueError(
                f"Expected float32 features with shape [batch, {MORAL_FEATURE_COUNT}]."
            )
        if not bool(torch.isfinite(features).all().item()):
            raise ValueError("Moral features must be finite.")
        if bool(((features < 0) | (features > 1)).any().item()):
            raise ValueError("Moral features must be between 0 and 1.")
        return self.layers(features).squeeze(-1)
