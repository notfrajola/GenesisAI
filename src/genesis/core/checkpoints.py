"""Versioned, weights-only checkpoints for the Genesis model."""
import math
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch
from torch.optim import Optimizer

from genesis.core.neural_network import GenesisNetwork

CHECKPOINT_FORMAT_VERSION = 1
MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    seed: int
    created_at: str
    torch_version: str
    optimizer_state_included: bool
    evaluation: dict[str, str | int | float] | None


def _validate_evaluation(
    evaluation: object,
) -> dict[str, str | int | float] | None:
    if evaluation is None:
        return None
    if not isinstance(evaluation, dict):
        raise TypeError("Checkpoint evaluation metadata must be a mapping.")
    if any(
        not isinstance(key, str)
        or type(value) not in (str, int, float)
        or (type(value) is float and not math.isfinite(value))
        for key, value in evaluation.items()
    ):
        raise ValueError("Checkpoint evaluation metadata contains invalid values.")
    return evaluation


def save_checkpoint(
    model: GenesisNetwork,
    path: Path,
    *,
    seed: int,
    optimizer: Optimizer | None = None,
    evaluation: dict[str, str | int | float] | None = None,
) -> CheckpointMetadata:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    checkpoint_path = Path(path)
    if checkpoint_path.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint_path}")
    validated_evaluation = _validate_evaluation(evaluation)

    created_at = datetime.now(UTC).isoformat()
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": asdict(model.config),
        "model_state": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "evaluation": validated_evaluation,
        "seed": seed,
        "created_at": created_at,
        "torch_version": str(torch.__version__),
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
        os.rename(temporary_path, checkpoint_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return CheckpointMetadata(
        seed=seed,
        created_at=created_at,
        torch_version=str(torch.__version__),
        optimizer_state_included=optimizer is not None,
        evaluation=validated_evaluation,
    )


def load_checkpoint(
    model: GenesisNetwork,
    path: Path,
    *,
    optimizer: Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> CheckpointMetadata:
    checkpoint_path = Path(path)
    size = checkpoint_path.stat().st_size
    if size > MAX_CHECKPOINT_BYTES:
        raise ValueError(
            f"Checkpoint exceeds the {MAX_CHECKPOINT_BYTES}-byte size limit."
        )
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint payload must be a mapping.")
    format_version = payload.get("format_version")
    if type(format_version) is not int or format_version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint format version.")
    if payload.get("model_config") != asdict(model.config):
        raise ValueError("Checkpoint architecture does not match the model.")
    seed = payload.get("seed")
    if type(seed) is not int or seed < 0:
        raise ValueError("Checkpoint seed is invalid.")
    created_at = payload.get("created_at")
    torch_version = payload.get("torch_version")
    if not isinstance(created_at, str) or not isinstance(torch_version, str):
        raise TypeError("Checkpoint metadata is incomplete.")

    saved_state = payload.get("model_state")
    current_state = model.state_dict()
    if not isinstance(saved_state, dict) or saved_state.keys() != current_state.keys():
        raise ValueError("Checkpoint model state does not match the model.")
    for name, current_value in current_state.items():
        saved_value = saved_state[name]
        if (
            not isinstance(saved_value, torch.Tensor)
            or saved_value.shape != current_value.shape
            or saved_value.dtype != current_value.dtype
        ):
            raise ValueError(f"Checkpoint tensor is invalid: {name}")

    optimizer_state = payload.get("optimizer_state")
    evaluation = _validate_evaluation(payload.get("evaluation"))
    if optimizer is not None and not isinstance(optimizer_state, dict):
        raise ValueError("Checkpoint does not contain optimizer state.")

    if optimizer is not None:
        optimizer.load_state_dict(optimizer_state)
    model.load_state_dict(saved_state, strict=True)
    return CheckpointMetadata(
        seed=seed,
        created_at=created_at,
        torch_version=torch_version,
        optimizer_state_included=isinstance(optimizer_state, dict),
        evaluation=evaluation,
    )
