"""Offline training and grouped validation for the local summarizer."""
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from genesis.core.configuration import GenesisConfig
from genesis.core.neural_network import GenesisNetwork
from genesis.memory.constants import (
    MIN_SUMMARIZER_CONTENT_GROUPS,
    MIN_SUMMARIZER_EXAMPLES,
)
from genesis.memory.summarizer import (
    MAX_SUMMARY_BYTES,
    SOURCE_PREFIX,
    SUMMARY_PREFIX,
    truncate_utf8_bytes,
)


@dataclass(frozen=True, slots=True)
class SummarizerExample:
    group_key: str
    source: str
    summary: str


@dataclass(frozen=True, slots=True)
class SummarizerMetrics:
    baseline_validation_score: float
    candidate_validation_score: float
    training_score: float
    training_examples: int
    validation_examples: int
    training_steps: int


MAX_SUMMARIZER_DATASET_BYTES = 64 * 1024 * 1024


def read_summarizer_dataset(path: Path) -> list[SummarizerExample]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Summarizer dataset not found: {dataset_path}")
    if dataset_path.stat().st_size > MAX_SUMMARIZER_DATASET_BYTES:
        raise ValueError("Summarizer dataset exceeds the size limit.")

    examples: list[SummarizerExample] = []
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid summarizer dataset JSON at line {line_number}."
                ) from error
            if (
                not isinstance(row, dict)
                or set(row) != {"group_key", "source", "summary"}
                or not isinstance(row["group_key"], str)
                or re.fullmatch(r"[0-9a-f]{64}", row["group_key"]) is None
                or not isinstance(row["source"], str)
                or not isinstance(row["summary"], str)
            ):
                raise ValueError(
                    f"Invalid summarizer dataset record at line {line_number}."
                )
            source = row["source"]
            summary = row["summary"]
            if not source or len(source.encode("utf-8")) > 65536:
                raise ValueError("Invalid summarizer source text.")
            if not summary or len(summary.encode("utf-8")) > MAX_SUMMARY_BYTES:
                raise ValueError("Invalid summarizer target text.")
            examples.append(
                SummarizerExample(
                    group_key=row["group_key"],
                    source=source,
                    summary=summary,
                )
            )
    return examples


def _split_by_group(
    examples: list[SummarizerExample],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[SummarizerExample], list[SummarizerExample]]:
    if len(examples) < MIN_SUMMARIZER_EXAMPLES:
        raise ValueError(
            f"Summarizer training requires at least {MIN_SUMMARIZER_EXAMPLES} examples."
        )
    groups = sorted({example.group_key for example in examples})
    if len(groups) < MIN_SUMMARIZER_CONTENT_GROUPS:
        raise ValueError(
            "Summarizer training requires at least "
            f"{MIN_SUMMARIZER_CONTENT_GROUPS} distinct content groups."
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


def _char_similarity(expected: str, actual: str) -> float:
    if not expected:
        return 1.0 if not actual else 0.0
    rows = len(expected) + 1
    columns = len(actual) + 1
    distances = list(range(columns))
    for row, expected_char in enumerate(expected, start=1):
        next_row = [row]
        for column, actual_char in enumerate(actual, start=1):
            next_row.append(
                min(
                    next_row[-1] + 1,
                    distances[column] + 1,
                    distances[column - 1] + (expected_char != actual_char),
                )
            )
        distances = next_row
    distance = distances[-1]
    return 1.0 - (distance / max(rows - 1, columns - 1))


def _extractive_baseline(source: str, maximum: int) -> str:
    return truncate_utf8_bytes(source, maximum)


def _prepare_ids(
    example: SummarizerExample,
    *,
    context_bytes: int,
) -> tuple[list[int], int]:
    prefix = SOURCE_PREFIX.encode("utf-8")
    separator = SUMMARY_PREFIX.encode("utf-8")
    summary = truncate_utf8_bytes(example.summary, MAX_SUMMARY_BYTES).encode("utf-8")
    source_budget = context_bytes - len(prefix) - len(separator) - len(summary) - 1
    if source_budget < 1:
        raise ValueError("Summarizer example cannot fit the configured context.")
    source = example.source.encode("utf-8")[:source_budget]
    combined = prefix + source + separator + summary
    summary_start = len(prefix) + len(source) + len(separator)
    return list(combined), summary_start


def train_summarizer_model(
    examples: list[SummarizerExample],
    *,
    config: GenesisConfig | None = None,
    steps: int = 200,
    batch_size: int = 16,
    validation_fraction: float = 0.2,
    seed: int = 1234,
    device: str | torch.device = "cpu",
) -> tuple[GenesisNetwork, SummarizerMetrics]:
    if type(steps) is not int or not 1 <= steps <= 2000:
        raise ValueError("Use between 1 and 2000 summarizer training steps.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    target_device = torch.device(device)
    if target_device.type not in {"cpu", "cuda"}:
        raise ValueError("Summarizer training supports only CPU or CUDA.")
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    training, validation = _split_by_group(
        examples,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    model_config = config or GenesisConfig()
    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = GenesisNetwork(model_config).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    prepared_training = [
        _prepare_ids(item, context_bytes=model_config.context_bytes)
        for item in training
    ]
    model.train()
    for _ in range(steps):
        indices = torch.randperm(
            len(prepared_training), generator=generator
        )[: min(batch_size, len(prepared_training))]
        batch_ids: list[list[int]] = []
        batch_starts: list[int] = []
        for index in indices.tolist():
            ids, summary_start = prepared_training[index]
            batch_ids.append(ids)
            batch_starts.append(summary_start)
        maximum_length = max(len(ids) for ids in batch_ids)
        input_tensor = torch.zeros(
            (len(batch_ids), maximum_length),
            dtype=torch.long,
            device=target_device,
        )
        target_tensor = torch.zeros_like(input_tensor)
        loss_mask = torch.zeros_like(input_tensor, dtype=torch.bool)
        for row, (ids, summary_start) in enumerate(zip(batch_ids, batch_starts)):
            input_tensor[row, : len(ids) - 1] = torch.tensor(
                ids[:-1], dtype=torch.long, device=target_device
            )
            target_tensor[row, : len(ids) - 1] = torch.tensor(
                ids[1:], dtype=torch.long, device=target_device
            )
            for target_position in range(summary_start, len(ids)):
                if target_position > 0:
                    loss_mask[row, target_position - 1] = True

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        loss = F.cross_entropy(
            logits[loss_mask],
            target_tensor[loss_mask],
            reduction="mean",
        )
        if not bool(torch.isfinite(loss).item()):
            raise ValueError("Summarizer training stopped: loss is not finite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        training_scores = [
            _char_similarity(
                item.summary,
                generate_summary(model, item.source, model_config, target_device),
            )
            for item in training
        ]
        baseline_scores = []
        candidate_scores = []
        for item in validation:
            baseline = _extractive_baseline(item.source, len(item.summary.encode("utf-8")))
            candidate = generate_summary(model, item.source, model_config, target_device)
            baseline_scores.append(_char_similarity(item.summary, baseline))
            candidate_scores.append(_char_similarity(item.summary, candidate))

    metrics = SummarizerMetrics(
        baseline_validation_score=sum(baseline_scores) / len(baseline_scores),
        candidate_validation_score=sum(candidate_scores) / len(candidate_scores),
        training_score=sum(training_scores) / len(training_scores),
        training_examples=len(training),
        validation_examples=len(validation),
        training_steps=steps,
    )
    if not all(
        math.isfinite(value)
        for value in (
            metrics.baseline_validation_score,
            metrics.candidate_validation_score,
            metrics.training_score,
        )
    ):
        raise ValueError("Summarizer evaluation produced a non-finite score.")
    return model, metrics


def generate_summary(
    model: GenesisNetwork,
    source: str,
    config: GenesisConfig | None = None,
    device: str | torch.device = "cpu",
) -> str:
    model_config = config or model.config
    target_device = torch.device(device)
    prefix = (
        SOURCE_PREFIX
        + truncate_utf8_bytes(source, max(1, model_config.context_bytes - 128))
        + SUMMARY_PREFIX
    )
    ids = list(prefix.encode("utf-8"))
    if len(ids) >= model_config.context_bytes:
        raise ValueError("Summarizer prompt exceeds the configured context.")
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(MAX_SUMMARY_BYTES):
                if len(ids) >= model_config.context_bytes:
                    break
                tensor = torch.tensor([ids], dtype=torch.long, device=target_device)
                logits = model(tensor)[0, -1]
                next_byte = int(torch.argmax(logits).item())
                ids.append(next_byte)
                if next_byte in (10, 13):
                    break
    finally:
        model.train(was_training)
    generated = bytes(ids[len(prefix.encode("utf-8")) :]).decode(
        "utf-8", errors="ignore"
    )
    return generated
