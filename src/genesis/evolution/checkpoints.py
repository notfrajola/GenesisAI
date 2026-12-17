"""Safe snapshots and rollback manifests for structural proposals."""
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

EVOLUTION_CHECKPOINT_FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class EvolutionCheckpointSnapshot:
    format_version: int
    proposal_id: str
    created_at: str
    source_checkpoint: Path
    snapshot_checkpoint: Path


def create_evolution_checkpoint_snapshot(
    proposal_id: str,
    source_checkpoint: Path,
    snapshot_directory: Path,
) -> EvolutionCheckpointSnapshot:
    if not isinstance(proposal_id, str) or not proposal_id:
        raise ValueError("proposal_id must be nonempty text.")
    if not isinstance(source_checkpoint, Path):
        raise TypeError("source_checkpoint must be a Path.")
    if not isinstance(snapshot_directory, Path):
        raise TypeError("snapshot_directory must be a Path.")
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {source_checkpoint}")
    snapshot_directory.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_directory / f"{proposal_id}-{uuid4().hex}.pt"
    manifest_path = snapshot_directory / f"{proposal_id}-{uuid4().hex}.json"
    if snapshot_path.exists() or manifest_path.exists():
        raise FileExistsError("Evolution snapshot path already exists.")
    created_at = datetime.now(UTC).isoformat()
    temporary_snapshot = snapshot_directory / f".{snapshot_path.name}.tmp"
    try:
        with (
            source_checkpoint.open("rb") as source,
            temporary_snapshot.open("xb") as destination,
        ):
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                destination.write(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        os.link(temporary_snapshot, snapshot_path)
    finally:
        if temporary_snapshot.exists():
            temporary_snapshot.unlink()

    manifest = {
        "format_version": EVOLUTION_CHECKPOINT_FORMAT_VERSION,
        "proposal_id": proposal_id,
        "created_at": created_at,
        "source_checkpoint": str(source_checkpoint.resolve()),
        "snapshot_checkpoint": str(snapshot_path.resolve()),
    }
    temporary_manifest = snapshot_directory / f".{manifest_path.name}.tmp"
    try:
        with temporary_manifest.open("x", encoding="utf-8") as destination:
            json.dump(manifest, destination, sort_keys=True, allow_nan=False)
            destination.flush()
            os.fsync(destination.fileno())
        os.link(temporary_manifest, manifest_path)
    finally:
        if temporary_manifest.exists():
            temporary_manifest.unlink()

    return EvolutionCheckpointSnapshot(
        format_version=EVOLUTION_CHECKPOINT_FORMAT_VERSION,
        proposal_id=proposal_id,
        created_at=created_at,
        source_checkpoint=source_checkpoint.resolve(),
        snapshot_checkpoint=snapshot_path.resolve(),
    )


def restore_evolution_checkpoint(
    snapshot: EvolutionCheckpointSnapshot,
    restore_target: Path,
) -> Path:
    if not isinstance(snapshot, EvolutionCheckpointSnapshot):
        raise TypeError("snapshot must be an EvolutionCheckpointSnapshot.")
    if not isinstance(restore_target, Path):
        raise TypeError("restore_target must be a Path.")
    if not snapshot.snapshot_checkpoint.is_file():
        raise FileNotFoundError(
            f"Evolution snapshot not found: {snapshot.snapshot_checkpoint}"
        )
    if restore_target.exists():
        raise FileExistsError(
            f"Rollback target already exists: {restore_target}"
        )
    restore_target.parent.mkdir(parents=True, exist_ok=True)
    os.link(snapshot.snapshot_checkpoint, restore_target)
    return restore_target.resolve()
