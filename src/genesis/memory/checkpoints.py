"""Safe checkpoints for the independent local summarizer."""
import math
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from genesis.core.neural_network import GenesisNetwork

SUMMARIZER_FORMAT_VERSION = 1
SUMMARIZER_MODEL_VERSION = "genesis-local-summarizer-v1"
MAX_SUMMARIZER_CHECKPOINT_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SummarizerCheckpointMetadata:
    seed: int
    created_at: str
    torch_version: str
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
        raise ValueError("Summarizer checkpoint evaluation metadata is invalid.")
    return value


def save_summarizer_checkpoint(
    model: GenesisNetwork,
    path: Path,
    *,
    seed: int,
    evaluation: dict[str, str | int | float],
) -> SummarizerCheckpointMetadata:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    validated_evaluation = _validate_evaluation(evaluation)
    checkpoint_path = Path(path)
    if checkpoint_path.exists():
        raise FileExistsError(f"Summarizer checkpoint already exists: {checkpoint_path}")

    created_at = datetime.now(UTC).isoformat()
    payload = {
        "format_version": SUMMARIZER_FORMAT_VERSION,
        "model_version": SUMMARIZER_MODEL_VERSION,
        "model_config": asdict(model.config),
        "model_state": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
        "seed": seed,
        "created_at": created_at,
        "torch_version": str(torch.__version__),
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
    return SummarizerCheckpointMetadata(
        seed=seed,
        created_at=created_at,
        torch_version=str(torch.__version__),
        evaluation=validated_evaluation,
    )


def load_summarizer_checkpoint(
    model: GenesisNetwork,
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
) -> SummarizerCheckpointMetadata:
    checkpoint_path = Path(path)
    if checkpoint_path.stat().st_size > MAX_SUMMARIZER_CHECKPOINT_BYTES:
        raise ValueError("Summarizer checkpoint exceeds the size limit.")
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("Summarizer checkpoint payload must be a mapping.")
    if (
        type(payload.get("format_version")) is not int
        or payload["format_version"] != SUMMARIZER_FORMAT_VERSION
        or payload.get("model_version") != SUMMARIZER_MODEL_VERSION
        or payload.get("model_config") != asdict(model.config)
    ):
        raise ValueError("Unsupported summarizer checkpoint format or architecture.")
    seed = payload.get("seed")
    created_at = payload.get("created_at")
    torch_version = payload.get("torch_version")
    if (
        type(seed) is not int
        or seed < 0
        or not isinstance(created_at, str)
        or not isinstance(torch_version, str)
    ):
        raise ValueError("Summarizer checkpoint metadata is incomplete.")

    saved_state = payload.get("model_state")
    current_state = model.state_dict()
    if not isinstance(saved_state, dict) or saved_state.keys() != current_state.keys():
        raise ValueError("Summarizer checkpoint model state does not match.")
    for name, current in current_state.items():
        saved = saved_state[name]
        if (
            not isinstance(saved, torch.Tensor)
            or saved.shape != current.shape
            or saved.dtype != current.dtype
        ):
            raise ValueError(f"Summarizer checkpoint tensor is invalid: {name}")
    model.load_state_dict(saved_state, strict=True)
    return SummarizerCheckpointMetadata(
        seed=seed,
        created_at=created_at,
        torch_version=torch_version,
        evaluation=_validate_evaluation(payload.get("evaluation")),
    )


def save_candidate_if_improved(
    model: GenesisNetwork,
    path: Path,
    *,
    seed: int,
    baseline_score: float,
    candidate_score: float,
    evaluation: dict[str, str | int | float],
) -> bool:
    if (
        not math.isfinite(baseline_score)
        or not math.isfinite(candidate_score)
        or not 0 <= baseline_score <= 1
        or not 0 <= candidate_score <= 1
    ):
        raise ValueError("Summarizer validation scores must be finite and in 0 to 1.")
    if candidate_score <= baseline_score:
        return False
    save_summarizer_checkpoint(model, path, seed=seed, evaluation=evaluation)
    return True
