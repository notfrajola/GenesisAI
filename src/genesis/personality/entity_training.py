"""Offline training and grouped validation for the local entity extractor."""
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from genesis.personality.entity_constants import (
    MIN_ENTITY_CONTENT_GROUPS,
    MIN_ENTITY_TRAINING_EXAMPLES,
)
from genesis.personality.entity_extractor import (
    LocalEntityExtractor,
    encode_entity_features,
)

MAX_ENTITY_DATASET_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class EntityTrainingExample:
    group_key: str
    text: str
    labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EntityTrainingMetrics:
    baseline_accuracy: float
    candidate_accuracy: float
    training_examples: int
    validation_examples: int
    training_steps: int


def read_entity_training_dataset(
    path: Path,
) -> tuple[list[EntityTrainingExample], tuple[str, ...]]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Entity dataset not found: {dataset_path}")
    if dataset_path.stat().st_size > MAX_ENTITY_DATASET_BYTES:
        raise ValueError("Entity dataset exceeds the size limit.")
    examples: list[EntityTrainingExample] = []
    labels: set[str] = set()
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid entity dataset JSON at line {line_number}."
                ) from error
            if (
                not isinstance(row, dict)
                or set(row) != {"group_key", "text", "labels"}
                or not isinstance(row["group_key"], str)
                or re.fullmatch(r"[0-9a-f]{64}", row["group_key"]) is None
                or not isinstance(row["text"], str)
                or not row["text"]
                or not isinstance(row["labels"], list)
                or not row["labels"]
                or any(not isinstance(label, str) or not label for label in row["labels"])
            ):
                raise ValueError(
                    f"Invalid entity dataset record at line {line_number}."
                )
            unique_labels = tuple(sorted(set(row["labels"])))
            labels.update(unique_labels)
            examples.append(
                EntityTrainingExample(
                    group_key=row["group_key"],
                    text=row["text"],
                    labels=unique_labels,
                )
            )
    if not examples:
        raise ValueError("Entity dataset contains no examples.")
    return examples, tuple(sorted(labels))


def _split_by_group(
    examples: list[EntityTrainingExample],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[EntityTrainingExample], list[EntityTrainingExample]]:
    if len(examples) < MIN_ENTITY_TRAINING_EXAMPLES:
        raise ValueError(
            f"Entity training requires at least {MIN_ENTITY_TRAINING_EXAMPLES} examples."
        )
    groups = sorted({item.group_key for item in examples})
    if len(groups) < MIN_ENTITY_CONTENT_GROUPS:
        raise ValueError(
            "Entity training requires at least "
            f"{MIN_ENTITY_CONTENT_GROUPS} distinct content groups."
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


def train_entity_extractor(
    examples: list[EntityTrainingExample],
    labels: tuple[str, ...],
    *,
    steps: int = 200,
    batch_size: int = 16,
    validation_fraction: float = 0.2,
    seed: int = 1234,
    device: str | torch.device = "cpu",
) -> tuple[LocalEntityExtractor, EntityTrainingMetrics]:
    if type(steps) is not int or not 1 <= steps <= 2000:
        raise ValueError("Use between 1 and 2000 entity training steps.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if not labels:
        raise ValueError("At least one entity label is required.")
    target_device = torch.device(device)
    if target_device.type not in {"cpu", "cuda"}:
        raise ValueError("Entity training supports only CPU or CUDA.")
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    training, validation = _split_by_group(
        examples,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    label_indexes = {label: index for index, label in enumerate(labels)}
    training_features = torch.tensor(
        [encode_entity_features(item.text) for item in training],
        dtype=torch.float32,
        device=target_device,
    )
    training_targets = torch.zeros(
        (len(training), len(labels)),
        dtype=torch.float32,
        device=target_device,
    )
    for row, item in enumerate(training):
        for label in item.labels:
            training_targets[row, label_indexes[label]] = 1.0

    validation_features = torch.tensor(
        [encode_entity_features(item.text) for item in validation],
        dtype=torch.float32,
        device=target_device,
    )
    validation_targets = torch.zeros(
        (len(validation), len(labels)),
        dtype=torch.float32,
        device=target_device,
    )
    for row, item in enumerate(validation):
        for label in item.labels:
            validation_targets[row, label_indexes[label]] = 1.0

    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = LocalEntityExtractor(labels).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    for _ in range(steps):
        indices = torch.randperm(
            len(training), generator=generator
        )[: min(batch_size, len(training))].to(target_device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(training_features[indices])
        loss = F.binary_cross_entropy_with_logits(
            logits,
            training_targets[indices],
        )
        if not bool(torch.isfinite(loss).item()):
            raise ValueError("Entity training stopped: loss is not finite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        candidate_predictions = (
            torch.sigmoid(model(validation_features)) >= 0.5
        )
        candidate_accuracy = float(
            torch.mean(
                (candidate_predictions == (validation_targets >= 0.5)).float()
            ).item()
        )
    baseline_predictions = torch.zeros_like(validation_targets, dtype=torch.bool)
    baseline_accuracy = float(
        torch.mean(
            (baseline_predictions == (validation_targets >= 0.5)).float()
        ).item()
    )
    metrics = EntityTrainingMetrics(
        baseline_accuracy=baseline_accuracy,
        candidate_accuracy=candidate_accuracy,
        training_examples=len(training),
        validation_examples=len(validation),
        training_steps=steps,
    )
    if not all(
        math.isfinite(value)
        for value in (
            metrics.baseline_accuracy,
            metrics.candidate_accuracy,
        )
    ):
        raise ValueError("Entity evaluation produced a non-finite metric.")
    return model, metrics
