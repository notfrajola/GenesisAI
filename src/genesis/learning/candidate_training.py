"""Validation data and acceptance policy for offline training candidates."""
import json
import math
from pathlib import Path

from genesis.core.checkpoints import save_checkpoint
from genesis.core.neural_network import GenesisNetwork, encode_text

MAX_VALIDATION_FILE_BYTES = 5 * 1024 * 1024
VALIDATION_LOSS_TOLERANCE = 1e-6


def load_validation_examples(path: Path) -> list[tuple[str, str]]:
    validation_path = Path(path)
    if validation_path.stat().st_size > MAX_VALIDATION_FILE_BYTES:
        raise ValueError(
            f"Validation file exceeds the {MAX_VALIDATION_FILE_BYTES}-byte limit."
        )
    examples: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    seen_prompts: set[str] = set()
    for line_number, line in enumerate(
        validation_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON on validation line {line_number}: {error.msg}."
            ) from error
        if (
            not isinstance(record, dict)
            or set(record) != {"prompt", "target"}
            or not isinstance(record["prompt"], str)
            or not isinstance(record["target"], str)
            or not encode_text(record["prompt"])
            or not encode_text(record["target"])
        ):
            raise ValueError(
                f"Validation line {line_number} must contain nonempty string "
                "fields named prompt and target only."
            )
        example = (record["prompt"], record["target"])
        if example in seen:
            raise ValueError(
                f"Duplicate validation example on line {line_number}."
            )
        if example[0] in seen_prompts:
            raise ValueError(
                f"Duplicate validation prompt on line {line_number}."
            )
        seen.add(example)
        seen_prompts.add(example[0])
        examples.append(example)
    if not examples:
        raise ValueError("Validation file must contain at least one example.")
    return examples


def require_held_out_prompts(
    training_examples: list[tuple[str, str]],
    validation_examples: list[tuple[str, str]],
) -> None:
    training_prompts = {prompt for prompt, _ in training_examples}
    overlap = training_prompts.intersection(
        prompt for prompt, _ in validation_examples
    )
    if overlap:
        raise ValueError(
            "Validation prompts must be distinct from all replay-buffer prompts."
        )


def mean_validation_loss(losses: list[float]) -> float:
    if not losses or any(not math.isfinite(loss) or loss < 0 for loss in losses):
        raise ValueError("Validation losses must be a nonempty list of finite values.")
    return sum(losses) / len(losses)


def candidate_is_acceptable(
    baseline_losses: list[float], candidate_losses: list[float]
) -> bool:
    if len(baseline_losses) != len(candidate_losses):
        raise ValueError("Baseline and candidate validation sets must match.")
    mean_validation_loss(baseline_losses)
    mean_validation_loss(candidate_losses)
    return all(
        candidate <= baseline + VALIDATION_LOSS_TOLERANCE
        for baseline, candidate in zip(baseline_losses, candidate_losses, strict=True)
    )


def save_candidate_if_acceptable(
    model: GenesisNetwork,
    path: Path,
    *,
    seed: int,
    baseline_losses: list[float],
    candidate_losses: list[float],
    evaluation: dict[str, str | int | float],
) -> bool:
    if not candidate_is_acceptable(baseline_losses, candidate_losses):
        return False
    save_checkpoint(model, path, seed=seed, evaluation=evaluation)
    return True
