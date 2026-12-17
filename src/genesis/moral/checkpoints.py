"""Safe, non-overwriting checkpoints for the independent Moral model."""
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from genesis.moral.model import (
    MORAL_HIDDEN_SIZE,
    MORAL_MODEL_FORMAT_VERSION,
    MORAL_MODEL_VERSION,
    MoralPriorityNetwork,
)

MAX_MORAL_CHECKPOINT_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class MoralCheckpointMetadata:
    seed: int
    created_at: str
    evaluation: dict[str, str | int | float]


def _validate_evaluation(
    value: object,
) -> dict[str, str | int | float]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str)
        or type(item) not in (str, int, float)
        or (type(item) is float and not math.isfinite(item))
        for key, item in value.items()
    ):
        raise ValueError("Moral checkpoint evaluation metadata is invalid.")
    return value


def save_moral_checkpoint(
    model: MoralPriorityNetwork,
    path: Path,
    *,
    seed: int,
    evaluation: dict[str, str | int | float],
) -> MoralCheckpointMetadata:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    validated_evaluation = _validate_evaluation(evaluation)
    checkpoint_path = Path(path)
    if checkpoint_path.exists():
        raise FileExistsError(f"Moral checkpoint already exists: {checkpoint_path}")

    created_at = datetime.now(UTC).isoformat()
    payload = {
        "format_version": MORAL_MODEL_FORMAT_VERSION,
        "model_version": MORAL_MODEL_VERSION,
        "hidden_size": MORAL_HIDDEN_SIZE,
        "model_state": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
        "seed": seed,
        "created_at": created_at,
        "evaluation": validated_evaluation,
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

    return MoralCheckpointMetadata(seed, created_at, validated_evaluation)


def load_moral_checkpoint(
    model: MoralPriorityNetwork,
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
) -> MoralCheckpointMetadata:
    checkpoint_path = Path(path)
    size = checkpoint_path.stat().st_size
    if size > MAX_MORAL_CHECKPOINT_BYTES:
        raise ValueError("Moral checkpoint exceeds the size limit.")
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("Moral checkpoint payload must be a mapping.")
    if (
        type(payload.get("format_version")) is not int
        or payload["format_version"] != MORAL_MODEL_FORMAT_VERSION
        or payload.get("model_version") != MORAL_MODEL_VERSION
        or type(payload.get("hidden_size")) is not int
        or payload["hidden_size"] != MORAL_HIDDEN_SIZE
    ):
        raise ValueError("Unsupported Moral checkpoint format or architecture.")
    seed = payload.get("seed")
    created_at = payload.get("created_at")
    if type(seed) is not int or seed < 0 or not isinstance(created_at, str):
        raise ValueError("Moral checkpoint metadata is incomplete.")

    saved_state = payload.get("model_state")
    current_state = model.state_dict()
    if not isinstance(saved_state, dict) or saved_state.keys() != current_state.keys():
        raise ValueError("Moral checkpoint model state does not match.")
    for name, current in current_state.items():
        saved = saved_state[name]
        if (
            not isinstance(saved, torch.Tensor)
            or saved.shape != current.shape
            or saved.dtype != current.dtype
        ):
            raise ValueError(f"Moral checkpoint tensor is invalid: {name}")

    evaluation = _validate_evaluation(payload.get("evaluation"))
    model.load_state_dict(saved_state, strict=True)
    return MoralCheckpointMetadata(seed, created_at, evaluation)


def save_candidate_if_improved(
    model: MoralPriorityNetwork,
    path: Path,
    *,
    seed: int,
    baseline_mae: float,
    candidate_mae: float,
    evaluation: dict[str, str | int | float],
) -> bool:
    if (
        not math.isfinite(baseline_mae)
        or not math.isfinite(candidate_mae)
        or baseline_mae < 0
        or candidate_mae < 0
    ):
        raise ValueError("Moral validation errors must be finite and nonnegative.")
    if candidate_mae >= baseline_mae - 1e-6:
        return False
    save_moral_checkpoint(model, path, seed=seed, evaluation=evaluation)
    return True
