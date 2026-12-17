"""Preservation-oriented plans for structural model variants."""
from dataclasses import dataclass
from pathlib import Path

from genesis.core.configuration import GenesisConfig

TRANSFER_FORMAT_VERSION = 1
TRANSFER_PLAN_VERSION = "preserving-function-v1"


@dataclass(frozen=True, slots=True)
class TransferPlan:
    format_version: int
    plan_version: str
    operation: str
    source_config: GenesisConfig
    target_config: GenesisConfig
    overlapping_width: int
    overlapping_layers: int
    source_checkpoint: Path
    status: str


def create_preserving_transfer_plan(
    source_config: GenesisConfig,
    target_config: GenesisConfig,
    *,
    source_checkpoint: Path,
    operation: str,
) -> TransferPlan:
    if operation not in {"expand", "prune"}:
        raise ValueError("operation must be expand or prune.")
    if not isinstance(source_checkpoint, Path):
        raise TypeError("source_checkpoint must be a Path.")
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {source_checkpoint}")
    if source_config.context_bytes != target_config.context_bytes:
        raise ValueError("Transfer requires an identical context length.")
    if source_config.heads != target_config.heads:
        raise ValueError("Transfer requires an identical attention-head count.")
    if source_config.ff_multiplier != target_config.ff_multiplier:
        raise ValueError("Transfer requires an identical feed-forward multiplier.")
    overlap_width = min(source_config.width, target_config.width)
    overlap_layers = min(source_config.layers, target_config.layers)
    if overlap_width < 1 or overlap_layers < 1:
        raise ValueError("Transfer has no overlapping architecture.")
    if operation == "expand" and target_config.width < source_config.width:
        raise ValueError("Expansion transfer cannot reduce width.")
    if operation == "expand" and target_config.layers < source_config.layers:
        raise ValueError("Expansion transfer cannot reduce layers.")
    if operation == "prune" and target_config.width > source_config.width:
        raise ValueError("Pruning transfer cannot increase width.")
    if operation == "prune" and target_config.layers > source_config.layers:
        raise ValueError("Pruning transfer cannot increase layers.")
    return TransferPlan(
        format_version=TRANSFER_FORMAT_VERSION,
        plan_version=TRANSFER_PLAN_VERSION,
        operation=operation,
        source_config=source_config,
        target_config=target_config,
        overlapping_width=overlap_width,
        overlapping_layers=overlap_layers,
        source_checkpoint=source_checkpoint,
        status="planned_not_applied",
    )
