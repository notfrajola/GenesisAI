"""Safe checkpoints for the independent local entity extractor."""
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from genesis.personality.entity_constants import (
    ENTITY_EXTRACTOR_FORMAT_VERSION,
    ENTITY_EXTRACTOR_MODEL_VERSION,
)
from genesis.personality.entity_extractor import LocalEntityExtractor

MAX_ENTITY_CHECKPOINT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class EntityCheckpointMetadata:
    seed: int
    created_at: str
    torch_version: str
    labels: tuple[str, ...]
    evaluation: dict[str, str | int | float]


def _validate_evaluation(value: object) -> dict[str, str | int | float]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str)
        or type(item) not in (str, int, float)
        or (type(item) is float and not math.isfinite(item))
        for key, item in value.items()
    ):
        raise ValueError("Entity checkpoint evaluation metadata is invalid.")
    return value


def save_entity_checkpoint(
    model: LocalEntityExtractor,
    labels: tuple[str, ...],
    path: Path,
    *,
    seed: int,
    evaluation: dict[str, str | int | float],
) -> EntityCheckpointMetadata:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if not labels or any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("labels must contain nonempty text.")
    checkpoint_path = Path(path)
    if checkpoint_path.exists():
        raise FileExistsError(f"Entity checkpoint already exists: {checkpoint_path}")
    created_at = datetime.now(UTC).isoformat()
    payload = {
        "format_version": ENTITY_EXTRACTOR_FORMAT_VERSION,
        "model_version": ENTITY_EXTRACTOR_MODEL_VERSION,
        "labels": list(labels),
        "model_state": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
        "seed": seed,
        "created_at": created_at,
        "torch_version": str(torch.__version__),
        "evaluation": _validate_evaluation(evaluation),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_name(
        f".{checkpoint_path.name}.{uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("xb") as checkpoint_file:
            torch.save(payload, checkpoint_file)
            checkpoint_file.flush()
            os.fsync(checkpoint_file.fileno())
        os.link(temporary_path, checkpoint_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return EntityCheckpointMetadata(
        seed=seed,
        created_at=created_at,
        torch_version=str(torch.__version__),
        labels=labels,
        evaluation=_validate_evaluation(evaluation),
    )


def read_entity_checkpoint_labels(path: Path) -> tuple[str, ...]:
    checkpoint_path = Path(path)
    if checkpoint_path.stat().st_size > MAX_ENTITY_CHECKPOINT_BYTES:
        raise ValueError("Entity checkpoint exceeds the size limit.")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("Entity checkpoint payload must be a mapping.")
    labels = payload.get("labels")
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or len(labels) != len(set(labels))
    ):
        raise ValueError("Entity checkpoint labels are invalid.")
    return tuple(labels)


def load_entity_checkpoint(
    model: LocalEntityExtractor,
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
) -> EntityCheckpointMetadata:
    checkpoint_path = Path(path)
    if checkpoint_path.stat().st_size > MAX_ENTITY_CHECKPOINT_BYTES:
        raise ValueError("Entity checkpoint exceeds the size limit.")
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("Entity checkpoint payload must be a mapping.")
    if (
        type(payload.get("format_version")) is not int
        or payload["format_version"] != ENTITY_EXTRACTOR_FORMAT_VERSION
        or payload.get("model_version") != ENTITY_EXTRACTOR_MODEL_VERSION
    ):
        raise ValueError("Unsupported entity checkpoint format.")
    labels = payload.get("labels")
    if (
        not isinstance(labels, list)
        or tuple(labels) != model.labels
    ):
        raise ValueError("Entity checkpoint labels do not match the model.")
    seed = payload.get("seed")
    created_at = payload.get("created_at")
    torch_version = payload.get("torch_version")
    if (
        type(seed) is not int
        or seed < 0
        or not isinstance(created_at, str)
        or not isinstance(torch_version, str)
    ):
        raise ValueError("Entity checkpoint metadata is incomplete.")
    saved_state = payload.get("model_state")
    current_state = model.state_dict()
    if not isinstance(saved_state, dict) or saved_state.keys() != current_state.keys():
        raise ValueError("Entity checkpoint model state does not match.")
    for name, current in current_state.items():
        saved = saved_state[name]
        if (
            not isinstance(saved, torch.Tensor)
            or saved.shape != current.shape
            or saved.dtype != current.dtype
        ):
            raise ValueError(f"Entity checkpoint tensor is invalid: {name}")
    model.load_state_dict(saved_state, strict=True)
    return EntityCheckpointMetadata(
        seed=seed,
        created_at=created_at,
        torch_version=torch_version,
        labels=tuple(labels),
        evaluation=_validate_evaluation(payload.get("evaluation")),
    )


def save_entity_candidate_if_improved(
    model: LocalEntityExtractor,
    labels: tuple[str, ...],
    path: Path,
    *,
    seed: int,
    baseline_accuracy: float,
    candidate_accuracy: float,
    evaluation: dict[str, str | int | float],
) -> bool:
    if (
        not math.isfinite(baseline_accuracy)
        or not math.isfinite(candidate_accuracy)
        or not 0 <= baseline_accuracy <= 1
        or not 0 <= candidate_accuracy <= 1
    ):
        raise ValueError("Entity validation accuracy must be finite and in 0 to 1.")
    if candidate_accuracy <= baseline_accuracy:
        return False
    save_entity_checkpoint(
        model,
        labels,
        path,
        seed=seed,
        evaluation=evaluation,
    )
    return True
