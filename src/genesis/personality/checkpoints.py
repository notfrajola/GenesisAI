"""Safe checkpoints for the independent local personality classifier."""
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from genesis.personality.classifier import LocalPersonalityClassifier
from genesis.personality.constants import (
    PERSONALITY_CLASSIFIER_FORMAT_VERSION,
    PERSONALITY_CLASSIFIER_MODEL_VERSION,
)

MAX_PERSONALITY_CHECKPOINT_BYTES = 64 * 1024 * 1024


def read_personality_checkpoint_topic_names(path: Path) -> tuple[str, ...]:
    checkpoint_path = Path(path)
    if checkpoint_path.stat().st_size > MAX_PERSONALITY_CHECKPOINT_BYTES:
        raise ValueError("Personality checkpoint exceeds the size limit.")
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(payload, dict):
        raise TypeError("Personality checkpoint payload must be a mapping.")
    topic_names = payload.get("topic_names")
    if (
        not isinstance(topic_names, list)
        or not topic_names
        or any(not isinstance(topic, str) or not topic for topic in topic_names)
        or len(topic_names) != len(set(topic_names))
    ):
        raise ValueError("Personality checkpoint topic metadata is invalid.")
    return tuple(topic_names)


@dataclass(frozen=True, slots=True)
class PersonalityCheckpointMetadata:
    seed: int
    created_at: str
    torch_version: str
    topic_names: tuple[str, ...]
    evaluation: dict[str, str | int | float]


def _validate_evaluation(value: object) -> dict[str, str | int | float]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str)
        or type(item) not in (str, int, float)
        or (type(item) is float and not math.isfinite(item))
        for key, item in value.items()
    ):
        raise ValueError("Personality checkpoint evaluation metadata is invalid.")
    return value


def save_personality_checkpoint(
    model: LocalPersonalityClassifier,
    topic_names: tuple[str, ...],
    path: Path,
    *,
    seed: int,
    evaluation: dict[str, str | int | float],
) -> PersonalityCheckpointMetadata:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if not topic_names or any(not isinstance(topic, str) or not topic for topic in topic_names):
        raise ValueError("topic_names must contain nonempty text labels.")
    checkpoint_path = Path(path)
    if checkpoint_path.exists():
        raise FileExistsError(f"Personality checkpoint already exists: {checkpoint_path}")

    created_at = datetime.now(UTC).isoformat()
    payload = {
        "format_version": PERSONALITY_CLASSIFIER_FORMAT_VERSION,
        "model_version": PERSONALITY_CLASSIFIER_MODEL_VERSION,
        "topic_count": len(topic_names),
        "topic_names": list(topic_names),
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
    return PersonalityCheckpointMetadata(
        seed=seed,
        created_at=created_at,
        torch_version=str(torch.__version__),
        topic_names=topic_names,
        evaluation=_validate_evaluation(evaluation),
    )


def load_personality_checkpoint(
    model: LocalPersonalityClassifier,
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
) -> PersonalityCheckpointMetadata:
    checkpoint_path = Path(path)
    if checkpoint_path.stat().st_size > MAX_PERSONALITY_CHECKPOINT_BYTES:
        raise ValueError("Personality checkpoint exceeds the size limit.")
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("Personality checkpoint payload must be a mapping.")
    if (
        type(payload.get("format_version")) is not int
        or payload["format_version"] != PERSONALITY_CLASSIFIER_FORMAT_VERSION
        or payload.get("model_version") != PERSONALITY_CLASSIFIER_MODEL_VERSION
    ):
        raise ValueError("Unsupported personality checkpoint format.")
    topic_names = payload.get("topic_names")
    if (
        not isinstance(topic_names, list)
        or not topic_names
        or any(not isinstance(topic, str) or not topic for topic in topic_names)
        or len(topic_names) != len(set(topic_names))
        or type(payload.get("topic_count")) is not int
        or payload["topic_count"] != len(topic_names)
        or model.topic_count != len(topic_names)
    ):
        raise ValueError("Personality checkpoint topic metadata is invalid.")
    seed = payload.get("seed")
    created_at = payload.get("created_at")
    torch_version = payload.get("torch_version")
    if (
        type(seed) is not int
        or seed < 0
        or not isinstance(created_at, str)
        or not isinstance(torch_version, str)
    ):
        raise ValueError("Personality checkpoint metadata is incomplete.")

    saved_state = payload.get("model_state")
    current_state = model.state_dict()
    if not isinstance(saved_state, dict) or saved_state.keys() != current_state.keys():
        raise ValueError("Personality checkpoint model state does not match.")
    for name, current in current_state.items():
        saved = saved_state[name]
        if (
            not isinstance(saved, torch.Tensor)
            or saved.shape != current.shape
            or saved.dtype != current.dtype
        ):
            raise ValueError(f"Personality checkpoint tensor is invalid: {name}")
    model.load_state_dict(saved_state, strict=True)
    return PersonalityCheckpointMetadata(
        seed=seed,
        created_at=created_at,
        torch_version=torch_version,
        topic_names=tuple(topic_names),
        evaluation=_validate_evaluation(payload.get("evaluation")),
    )


def save_personality_candidate_if_improved(
    model: LocalPersonalityClassifier,
    topic_names: tuple[str, ...],
    path: Path,
    *,
    seed: int,
    baseline_style_mae: float,
    candidate_style_mae: float,
    baseline_topic_accuracy: float,
    candidate_topic_accuracy: float,
    evaluation: dict[str, str | int | float],
) -> bool:
    scores = (
        baseline_style_mae,
        candidate_style_mae,
        baseline_topic_accuracy,
        candidate_topic_accuracy,
    )
    if any(not math.isfinite(score) or score < 0 for score in scores):
        raise ValueError("Personality validation metrics must be finite and nonnegative.")
    if (
        candidate_style_mae >= baseline_style_mae
        or candidate_topic_accuracy <= baseline_topic_accuracy
    ):
        return False
    save_personality_checkpoint(
        model,
        topic_names,
        path,
        seed=seed,
        evaluation=evaluation,
    )
    return True
