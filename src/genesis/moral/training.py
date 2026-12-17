"""Offline fitting of the separate Moral retention-priority model."""
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from genesis.moral.constants import (
    MIN_MORAL_CONTENT_GROUPS,
    MIN_MORAL_TRAINING_EXAMPLES,
)
from genesis.moral.model import MoralPriorityNetwork

MAX_MORAL_DATASET_BYTES = 16 * 1024 * 1024
MORAL_FEATURE_COUNT = 5


@dataclass(frozen=True, slots=True)
class MoralTrainingExample:
    group_key: str
    features: tuple[float, ...]
    target: float


@dataclass(frozen=True, slots=True)
class MoralTrainingMetrics:
    baseline_validation_mae: float
    candidate_validation_mae: float
    training_mae: float
    training_examples: int
    validation_examples: int
    training_steps: int


def read_moral_training_dataset(path: Path) -> list[MoralTrainingExample]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Moral dataset not found: {dataset_path}")
    if dataset_path.stat().st_size > MAX_MORAL_DATASET_BYTES:
        raise ValueError("Moral dataset exceeds the size limit.")
    examples = []
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid Moral dataset JSON at line {line_number}."
                ) from error
            if (
                not isinstance(row, dict)
                or set(row) != {"group_key", "features", "target"}
                or not isinstance(row["group_key"], str)
                or re.fullmatch(r"[0-9a-f]{64}", row["group_key"]) is None
                or not isinstance(row["features"], list)
                or len(row["features"]) != MORAL_FEATURE_COUNT
                or any(
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                    for value in row["features"]
                )
                or type(row["target"]) not in (int, float)
                or not math.isfinite(row["target"])
                or not 0 <= row["target"] <= 1
            ):
                raise ValueError(
                    f"Invalid Moral dataset record at line {line_number}."
                )
            examples.append(
                MoralTrainingExample(
                    group_key=row["group_key"],
                    features=tuple(float(value) for value in row["features"]),
                    target=float(row["target"]),
                )
            )
    return examples


def _split_by_group(
    examples: list[MoralTrainingExample],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[MoralTrainingExample], list[MoralTrainingExample]]:
    if len(examples) < MIN_MORAL_TRAINING_EXAMPLES:
        raise ValueError(
            "Moral training requires at least "
            f"{MIN_MORAL_TRAINING_EXAMPLES} rated memories."
        )
    groups = sorted({example.group_key for example in examples})
    if len(groups) < MIN_MORAL_CONTENT_GROUPS:
        raise ValueError(
            "Moral training requires at least "
            f"{MIN_MORAL_CONTENT_GROUPS} distinct content groups."
        )
    if (
        not math.isfinite(validation_fraction)
        or not 0.1 <= validation_fraction <= 0.5
    ):
        raise ValueError("validation_fraction must be between 0.1 and 0.5.")

    random.Random(seed).shuffle(groups)
    validation_group_count = max(2, round(len(groups) * validation_fraction))
    validation_group_count = min(validation_group_count, len(groups) - 1)
    validation_groups = set(groups[:validation_group_count])
    training = [item for item in examples if item.group_key not in validation_groups]
    validation = [item for item in examples if item.group_key in validation_groups]
    return training, validation


def train_moral_priority_model(
    examples: list[MoralTrainingExample],
    *,
    steps: int = 200,
    batch_size: int = 16,
    validation_fraction: float = 0.2,
    seed: int = 1234,
    device: str | torch.device = "cpu",
) -> tuple[MoralPriorityNetwork, MoralTrainingMetrics]:
    if type(steps) is not int or not 1 <= steps <= 2_000:
        raise ValueError("Use between 1 and 2000 Moral training steps.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    target_device = torch.device(device)
    if target_device.type not in {"cpu", "cuda"}:
        raise ValueError("Moral training supports only CPU or CUDA.")
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; Moral training has no fallback.")
    if any(
        not item.group_key
        or len(item.features) != 5
        or any(
            not math.isfinite(value) or not 0 <= value <= 1
            for value in item.features
        )
        or not math.isfinite(item.target)
        or not 0 <= item.target <= 1
        for item in examples
    ):
        raise ValueError("Moral training data contains invalid features or labels.")

    training, validation = _split_by_group(
        examples,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = MoralPriorityNetwork().to(target_device)
    training_features = torch.tensor(
        [item.features for item in training],
        dtype=torch.float32,
        device=target_device,
    )
    training_targets = torch.tensor(
        [item.target for item in training], dtype=torch.float32, device=target_device
    )
    validation_features = torch.tensor(
        [item.features for item in validation],
        dtype=torch.float32,
        device=target_device,
    )
    validation_targets = torch.tensor(
        [item.target for item in validation],
        dtype=torch.float32,
        device=target_device,
    )

    baseline_target = training_targets.mean()
    baseline_mae = float(
        torch.mean(torch.abs(validation_targets - baseline_target)).item()
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    effective_batch_size = min(batch_size, len(training))
    was_training = model.training
    model.train()
    try:
        for _ in range(steps):
            indices = torch.randperm(
                len(training), generator=generator
            )[:effective_batch_size].to(target_device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(training_features[indices])
            loss = F.mse_loss(predictions, training_targets[indices])
            if not bool(torch.isfinite(loss).item()):
                raise ValueError("Moral training stopped: loss is not finite.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            candidate_mae = float(
                torch.mean(
                    torch.abs(model(validation_features) - validation_targets)
                ).item()
            )
            training_mae = float(
                torch.mean(
                    torch.abs(model(training_features) - training_targets)
                ).item()
            )
        if not math.isfinite(candidate_mae) or not math.isfinite(training_mae):
            raise ValueError("Moral evaluation produced a non-finite error.")
    finally:
        model.train(was_training)

    return model, MoralTrainingMetrics(
        baseline_validation_mae=baseline_mae,
        candidate_validation_mae=candidate_mae,
        training_mae=training_mae,
        training_examples=len(training),
        validation_examples=len(validation),
        training_steps=steps,
    )
