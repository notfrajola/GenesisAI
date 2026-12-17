import json

import pytest
import torch

from genesis.personality.entity_checkpoints import (
    load_entity_checkpoint,
    read_entity_checkpoint_labels,
    save_entity_candidate_if_improved,
    save_entity_checkpoint,
)
from genesis.personality.entity_extractor import (
    LocalEntityExtractor,
    encode_entity_features,
)
from genesis.personality.entity_training import (
    read_entity_training_dataset,
)


def test_entity_dataset_is_validated_and_grouped(tmp_path) -> None:
    dataset = tmp_path / "entities.jsonl"
    rows = [
        {
            "group_key": f"{group:064x}",
            "text": f"A equipe de {group} em Sao Paulo",
            "labels": ["organization"] if group % 2 else ["location"],
        }
        for group in range(20)
    ]
    dataset.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    examples, labels = read_entity_training_dataset(dataset)
    assert len(examples) == 20
    assert len({item.group_key for item in examples}) == 20
    assert labels == ("location", "organization")

    rows[0]["labels"] = []
    dataset.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid entity dataset record"):
        read_entity_training_dataset(dataset)


def test_entity_features_shape_and_candidate_output() -> None:
    features = encode_entity_features("Sao Paulo")
    assert len(features) == 256
    assert abs(sum(features) - 1.0) < 1e-6

    model = LocalEntityExtractor(("location", "organization"))
    logits = model(torch.tensor([features], dtype=torch.float32))
    assert logits.shape == (1, 2)
    candidates = model.extract("Sao Paulo", minimum_confidence=0.99)
    assert isinstance(candidates, list)

    with pytest.raises(ValueError, match="float32"):
        model(torch.ones((1, 256), dtype=torch.float64))
    with pytest.raises(ValueError, match="minimum_confidence"):
        model.extract("Sao Paulo", minimum_confidence=0)


def test_entity_checkpoint_round_trip_and_improvement_gate(tmp_path) -> None:
    model = LocalEntityExtractor(("location", "organization"))
    checkpoint = tmp_path / "entity.pt"
    save_entity_checkpoint(
        model,
        ("location", "organization"),
        checkpoint,
        seed=1234,
        evaluation={
            "suite": "grouped-entity-extractor-v1",
            "passed": 1,
        },
    )
    assert read_entity_checkpoint_labels(checkpoint) == (
        "location",
        "organization",
    )
    loaded = load_entity_checkpoint(
        LocalEntityExtractor(("location", "organization")),
        checkpoint,
    )
    assert loaded.seed == 1234
    assert loaded.labels == ("location", "organization")

    assert not save_entity_candidate_if_improved(
        model,
        ("location", "organization"),
        tmp_path / "rejected.pt",
        seed=1234,
        baseline_accuracy=0.8,
        candidate_accuracy=0.75,
        evaluation={"suite": "grouped-entity-extractor-v1"},
    )
    assert not (tmp_path / "rejected.pt").exists()


def test_entity_checkpoint_does_not_overwrite(tmp_path) -> None:
    model = LocalEntityExtractor(("location",))
    checkpoint = tmp_path / "existing.pt"
    save_entity_checkpoint(
        model,
        ("location",),
        checkpoint,
        seed=1,
        evaluation={"suite": "grouped-entity-extractor-v1"},
    )
    with pytest.raises(FileExistsError, match="already exists"):
        save_entity_checkpoint(
            model,
            ("location",),
            checkpoint,
            seed=2,
            evaluation={"suite": "grouped-entity-extractor-v1"},
        )
