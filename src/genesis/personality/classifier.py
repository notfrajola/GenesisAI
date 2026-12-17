"""Independent local classifier for style preferences and topics."""
import torch
from torch import nn

from genesis.personality.constants import (
    PERSONALITY_BYTE_FEATURE_COUNT,
    PERSONALITY_CLASSIFIER_HIDDEN_SIZE,
)


def encode_text_features(text: str, maximum_bytes: int = 4096) -> tuple[float, ...]:
    if not isinstance(text, str):
        raise TypeError("classifier text must be text.")
    if type(maximum_bytes) is not int or maximum_bytes < 1:
        raise ValueError("maximum_bytes must be a positive integer.")
    content = text.encode("utf-8")[:maximum_bytes]
    if not content:
        raise ValueError("classifier text must not be empty.")
    counts = [0] * PERSONALITY_BYTE_FEATURE_COUNT
    for value in content:
        counts[value] += 1
    total = float(len(content))
    return tuple(count / total for count in counts)


class LocalPersonalityClassifier(nn.Module):
    def __init__(self, topic_count: int) -> None:
        super().__init__()
        if type(topic_count) is not int or topic_count < 1:
            raise ValueError("topic_count must be a positive integer.")
        self.topic_count = topic_count
        self.hidden = nn.Sequential(
            nn.Linear(PERSONALITY_BYTE_FEATURE_COUNT, PERSONALITY_CLASSIFIER_HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(PERSONALITY_CLASSIFIER_HIDDEN_SIZE, PERSONALITY_CLASSIFIER_HIDDEN_SIZE),
            nn.Tanh(),
        )
        self.style_head = nn.Sequential(
            nn.Linear(PERSONALITY_CLASSIFIER_HIDDEN_SIZE, 1),
            nn.Sigmoid(),
        )
        self.topic_head = nn.Linear(PERSONALITY_CLASSIFIER_HIDDEN_SIZE, topic_count)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            features.ndim != 2
            or features.shape[1] != PERSONALITY_BYTE_FEATURE_COUNT
            or features.dtype != torch.float32
        ):
            raise ValueError(
                "Expected float32 features with shape "
                f"[batch, {PERSONALITY_BYTE_FEATURE_COUNT}]."
            )
        if not bool(torch.isfinite(features).all().item()):
            raise ValueError("Classifier features must be finite.")
        if bool(((features < 0) | (features > 1)).any().item()):
            raise ValueError("Classifier features must be between 0 and 1.")
        hidden = self.hidden(features)
        style = self.style_head(hidden).squeeze(-1)
        topics = self.topic_head(hidden)
        return style, topics

    def predict(self, text: str) -> tuple[float, list[float]]:
        was_training = self.training
        self.eval()
        try:
            features = torch.tensor(
                [encode_text_features(text)],
                dtype=torch.float32,
                device=next(self.parameters()).device,
            )
            with torch.inference_mode():
                style, topics = self(features)
            style_value = 1.0 + 3.0 * float(style.item())
            topic_values = [
                float(value)
                for value in torch.sigmoid(topics).squeeze(0).tolist()
            ]
            return style_value, topic_values
        finally:
            self.train(was_training)
