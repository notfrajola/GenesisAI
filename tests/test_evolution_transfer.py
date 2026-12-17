import pytest

from genesis.core.configuration import GenesisConfig
from genesis.evolution.transfer import (
    create_preserving_transfer_plan,
)


def test_transfer_plan_requires_source_checkpoint_and_compatible_context(tmp_path) -> None:
    checkpoint = tmp_path / "baseline.pt"
    checkpoint.write_bytes(b"checkpoint")
    baseline = GenesisConfig()
    expanded = GenesisConfig(width=400)

    plan = create_preserving_transfer_plan(
        baseline,
        expanded,
        source_checkpoint=checkpoint,
        operation="expand",
    )
    assert plan.status == "planned_not_applied"
    assert plan.overlapping_width == 320
    assert plan.overlapping_layers == 4

    with pytest.raises(FileNotFoundError, match="Baseline checkpoint not found"):
        create_preserving_transfer_plan(
            baseline,
            expanded,
            source_checkpoint=tmp_path / "missing.pt",
            operation="expand",
        )

    incompatible = GenesisConfig(context_bytes=128)
    with pytest.raises(ValueError, match="identical context"):
        create_preserving_transfer_plan(
            baseline,
            incompatible,
            source_checkpoint=checkpoint,
            operation="expand",
        )


def test_transfer_plan_rejects_wrong_operation_direction(tmp_path) -> None:
    checkpoint = tmp_path / "baseline.pt"
    checkpoint.write_bytes(b"checkpoint")
    baseline = GenesisConfig()
    narrower = GenesisConfig(width=240)

    with pytest.raises(ValueError, match="cannot reduce width"):
        create_preserving_transfer_plan(
            baseline,
            narrower,
            source_checkpoint=checkpoint,
            operation="expand",
        )
    plan = create_preserving_transfer_plan(
        baseline,
        narrower,
        source_checkpoint=checkpoint,
        operation="prune",
    )
    assert plan.overlapping_width == 240
