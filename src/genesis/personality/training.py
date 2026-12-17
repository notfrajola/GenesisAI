"""Offline training and grouped validation for the local personality classifier."""
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from genesis.personality.classifier import (
    LocalPersonalityClassifier,
    encode_text_features,
)
from genesis.personality.constants import (
    MIN_PERSONALITY_CONTENT_GROUPS,
    MIN_PERSONALITY_TRAINING_EXAMPLES,
)

MAX_PERSONALITY_DATASET_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PersonalityTrainingExample:
    group_key: str
    text: str
    style_value: float
    topic_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PersonalityTrainingMetrics:
    baseline_style_mae: float
    candidate_style_mae: float
    baseline_topic_accuracy: float
    candidate_topic_accuracy: float
    training_examples: int
    validation_examples: int
    training_steps: int


def read_personality_training_dataset(
    path: Path,
) -> tuple[list[PersonalityTrainingExample], tuple[str, ...]]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Personality dataset not found: {dataset_path}")
    if dataset_path.stat().st_size > MAX_PERSONALITY_DATASET_BYTES:
        raise ValueError("Personality dataset exceeds the size limit.")

    examples: list[PersonalityTrainingExample] = []
    topic_names: set[str] = set()
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid personality dataset JSON at line {line_number}."
                ) from error
            if (
                not isinstance(row, dict)
                or set(row) != {"group_key", "text", "style_value", "topics"}
                or not isinstance(row["group_key"], str)
                or re.fullmatch(r"[0-9a-f]{64}", row["group_key"]) is None
                or not isinstance(row["text"], str)
                or not row["text"]
                or type(row["style_value"]) not in (int, float)
                or not math.isfinite(row["style_value"])
                or not 1 <= row["style_value"] <= 4
                or not isinstance(row["topics"], list)
                or not row["topics"]
                or any(not isinstance(topic, str) or not topic for topic in row["topics"])
            ):
                raise ValueError(
                    f"Invalid personality dataset record at line {line_number}."
                )
            unique_topics = tuple(sorted(set(row["topics"])))
            topic_names.update(unique_topics)
            examples.append(
                PersonalityTrainingExample(
                    group_key=row["group_key"],
                    text=row["text"],
                    style_value=float(row["style_value"]),
                    topic_names=unique_topics,
                )
            )
    if not examples:
        raise ValueError("Personality dataset contains no examples.")
    return examples, tuple(sorted(topic_names))


def _split_by_group(
    examples: list[PersonalityTrainingExample],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[PersonalityTrainingExample], list[PersonalityTrainingExample]]:
    if len(examples) < MIN_PERSONALITY_TRAINING_EXAMPLES:
        raise ValueError(
            "Personality training requires at least "
            f"{MIN_PERSONALITY_TRAINING_EXAMPLES} examples."
        )
    groups = sorted({item.group_key for item in examples})
    if len(groups) < MIN_PERSONALITY_CONTENT_GROUPS:
        raise ValueError(
            "Personality training requires at least "
            f"{MIN_PERSONALITY_CONTENT_GROUPS} distinct content groups."
        )
    if not math.isfinite(validation_fraction) or not 0.1 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.1 and 0.5.")
    random.Random(seed).shuffle(groups)
    validation_count = max(2, round(len(groups) * validation_fraction))
    validation_count = min(validation_count, len(groups) - 1)
    validation_groups = set(groups[:validation_count])
    training = [item for item in examples if item.group_key not in validation_groups]
    validation = [item for item in examples if item.group_key in validation_groups]
    return training, validation


def train_personality_classifier(
    examples: list[PersonalityTrainingExample],
    topic_names: tuple[str, ...],
    *,
    steps: int = 200,
    batch_size: int = 16,
    validation_fraction: float = 0.2,
    seed: int = 1234,
    device: str | torch.device = "cpu",
) -> tuple[LocalPersonalityClassifier, PersonalityTrainingMetrics]:
    if type(steps) is not int or not 1 <= steps <= 2000:
        raise ValueError("Use between 1 and 2000 personality training steps.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if not topic_names:
        raise ValueError("At least one topic label is required.")
    target_device = torch.device(device)
    if target_device.type not in {"cpu", "cuda"}:
        raise ValueError("Personality training supports only CPU or CUDA.")
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    training, validation = _split_by_group(
        examples,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    topic_indexes = {name: index for index, name in enumerate(topic_names)}
    training_features = torch.tensor(
        [encode_text_features(item.text) for item in training],
        dtype=torch.float32,
        device=target_device,
    )
    training_style = torch.tensor(
        [(item.style_value - 1.0) / 3.0 for item in training],
        dtype=torch.float32,
        device=target_device,
    )
    training_topics = torch.zeros(
        (len(training), len(topic_names)),
        dtype=torch.float32,
        device=target_device,
    )
    for row, item in enumerate(training):
        for topic in item.topic_names:
            training_topics[row, topic_indexes[topic]] = 1.0

    validation_features = torch.tensor(
        [encode_text_features(item.text) for item in validation],
        dtype=torch.float32,
        device=target_device,
    )
    validation_style = torch.tensor(
        [(item.style_value - 1.0) / 3.0 for item in validation],
        dtype=torch.float32,
        device=target_device,
    )
    validation_topics = torch.zeros(
        (len(validation), len(topic_names)),
        dtype=torch.float32,
        device=target_device,
    )
    for row, item in enumerate(validation):
        for topic in item.topic_names:
            validation_topics[row, topic_indexes[topic]] = 1.0

    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = LocalPersonalityClassifier(len(topic_names)).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    for _ in range(steps):
        indices = torch.randperm(
            len(training), generator=generator
        )[: min(batch_size, len(training))].to(target_device)
        optimizer.zero_grad(set_to_none=True)
        style, topics = model(training_features[indices])
        loss = F.mse_loss(style, training_style[indices]) + F.binary_cross_entropy_with_logits(
            topics, training_topics[indices]
        )
        if not bool(torch.isfinite(loss).item()):
            raise ValueError("Personality training stopped: loss is not finite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        predicted_style, predicted_topics = model(validation_features)
        predicted_style = predicted_style * 3.0 + 1.0
        original_validation_style = validation_style * 3.0 + 1.0
        candidate_style_mae = float(
            torch.mean(torch.abs(predicted_style - original_validation_style)).item()
        )
        predicted_topics = torch.sigmoid(predicted_topics) >= 0.5
        candidate_topic_accuracy = float(
            torch.mean((predicted_topics == (validation_topics >= 0.5)).float()).item()
        )

    baseline_style = training_style.mean().item() * 3.0 + 1.0
    baseline_style_mae = float(
        torch.mean(torch.abs(original_validation_style - baseline_style)).item()
    )
    negative_topic_probability = 1.0 - validation_topics.mean().item()
    baseline_topic_accuracy = float(
        torch.mean(
            (
                (torch.zeros_like(validation_topics) >= 0.5)
                == (validation_topics >= 0.5)
            ).float()
        ).item()
    )
    baseline_topic_accuracy = max(baseline_topic_accuracy, negative_topic_probability)

    metrics = PersonalityTrainingMetrics(
        baseline_style_mae=baseline_style_mae,
        candidate_style_mae=candidate_style_mae,
        baseline_topic_accuracy=baseline_topic_accuracy,
        candidate_topic_accuracy=candidate_topic_accuracy,
        training_examples=len(training),
        validation_examples=len(validation),
        training_steps=steps,
    )
    if not all(
        math.isfinite(value)
        for value in (
            metrics.baseline_style_mae,
            metrics.candidate_style_mae,
            metrics.baseline_topic_accuracy,
            metrics.candidate_topic_accuracy,
        )
    ):
        raise ValueError("Personality evaluation produced a non-finite metric.")
    return model, metrics
