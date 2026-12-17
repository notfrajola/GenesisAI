import pytest

from genesis.evolution.checkpoints import (
    create_evolution_checkpoint_snapshot,
    restore_evolution_checkpoint,
)


def test_evolution_snapshot_and_restore_are_non_overwriting(tmp_path) -> None:
    source = tmp_path / "baseline.pt"
    source.write_bytes(b"baseline-checkpoint")
    snapshot_directory = tmp_path / "snapshots"

    snapshot = create_evolution_checkpoint_snapshot(
        "proposal-123",
        source,
        snapshot_directory,
    )
    assert snapshot.proposal_id == "proposal-123"
    assert snapshot.snapshot_checkpoint.is_file()
    assert snapshot.snapshot_checkpoint.read_bytes() == b"baseline-checkpoint"

    restore_target = tmp_path / "restored.pt"
    restored = restore_evolution_checkpoint(snapshot, restore_target)
    assert restored == restore_target.resolve()
    assert restored.read_bytes() == b"baseline-checkpoint"

    with pytest.raises(FileExistsError, match="Rollback target already exists"):
        restore_evolution_checkpoint(snapshot, restore_target)


def test_evolution_snapshot_requires_source_checkpoint(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Source checkpoint not found"):
        create_evolution_checkpoint_snapshot(
            "proposal-missing",
            tmp_path / "missing.pt",
            tmp_path / "snapshots",
        )
