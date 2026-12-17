"""Independent local entity-extraction candidate model."""
import math
from dataclasses import dataclass

import torch
from torch import nn

BYTE_FEATURE_COUNT = 256
ENTITY_HIDDEN_SIZE = 64
MAX_ENTITY_TEXT_BYTES = 4096


@dataclass(frozen=True, slots=True)
class ExtractedEntity:
    label: str
    text: str
    start: int
    end: int
    confidence: float


def encode_entity_features(text: str) -> tuple[float, ...]:
    if not isinstance(text, str):
        raise TypeError("entity text must be text.")
    content = text.encode("utf-8")[:MAX_ENTITY_TEXT_BYTES]
    if not content:
        raise ValueError("entity text must not be empty.")
    counts = [0] * BYTE_FEATURE_COUNT
    for value in content:
        counts[value] += 1
    total = float(len(content))
    return tuple(count / total for count in counts)


class LocalEntityExtractor(nn.Module):
    def __init__(self, labels: tuple[str, ...]) -> None:
        super().__init__()
        if (
            not labels
            or any(not isinstance(label, str) or not label for label in labels)
            or len(labels) != len(set(labels))
        ):
            raise ValueError("Entity labels must contain unique nonempty text.")
        self.labels = labels
        self.network = nn.Sequential(
            nn.Linear(BYTE_FEATURE_COUNT, ENTITY_HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(ENTITY_HIDDEN_SIZE, len(labels)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if (
            features.ndim != 2
            or features.shape[1] != BYTE_FEATURE_COUNT
            or features.dtype != torch.float32
        ):
            raise ValueError(
                f"Expected float32 features with shape [batch, {BYTE_FEATURE_COUNT}]."
            )
        if not bool(torch.isfinite(features).all().item()):
            raise ValueError("Entity features must be finite.")
        if bool(((features < 0) | (features > 1)).any().item()):
            raise ValueError("Entity features must be between 0 and 1.")
        return self.network(features)

    def extract(self, text: str, minimum_confidence: float = 0.7) -> list[ExtractedEntity]:
        if (
            type(minimum_confidence) not in (int, float)
            or isinstance(minimum_confidence, bool)
            or not math.isfinite(minimum_confidence)
            or not 0 < minimum_confidence <= 1
        ):
            raise ValueError("minimum_confidence must be greater than 0 and at most 1.")
        if not isinstance(text, str) or not text:
            raise ValueError("entity text must be nonempty text.")
        was_training = self.training
        self.eval()
        candidates: list[ExtractedEntity] = []
        try:
            text_bytes = text.encode("utf-8")
            for start in range(0, len(text_bytes), 16):
                window = text_bytes[start : start + 128]
                if not window:
                    continue
                window_text = window.decode("utf-8", errors="ignore")
                features = torch.tensor(
                    [encode_entity_features(window_text)],
                    dtype=torch.float32,
                    device=next(self.parameters()).device,
                )
                with torch.inference_mode():
                    probabilities = torch.sigmoid(self(features)).squeeze(0)
                for index, probability in enumerate(probabilities.tolist()):
                    confidence = float(probability)
                    if confidence >= minimum_confidence:
                        candidates.append(
                            ExtractedEntity(
                                label=self.labels[index],
                                text=window_text,
                                start=start,
                                end=min(start + len(window), len(text_bytes)),
                                confidence=confidence,
                            )
                        )
        finally:
            self.train(was_training)
        unique: dict[tuple[str, int, int], ExtractedEntity] = {}
        for candidate in candidates:
            key = (candidate.label, candidate.start, candidate.end)
            previous = unique.get(key)
            if previous is None or candidate.confidence > previous.confidence:
                unique[key] = candidate
        return sorted(
            unique.values(),
            key=lambda item: (item.start, item.end, item.label),
        )
