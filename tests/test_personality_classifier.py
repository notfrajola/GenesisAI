import json

import pytest
import torch

from genesis.personality.checkpoints import (
    load_personality_checkpoint,
    read_personality_checkpoint_topic_names,
    save_personality_candidate_if_improved,
    save_personality_checkpoint,
)
from genesis.personality.classifier import (
    LocalPersonalityClassifier,
    encode_text_features,
)
from genesis.personality.training import (
    read_personality_training_dataset,
)


def test_personality_dataset_is_text_local_and_grouped(tmp_path) -> None:
    dataset = tmp_path / "personality.jsonl"
    rows = [
        {
            "group_key": f"{group:064x}",
            "text": f"Pergunta sobre {group}",
            "style_value": 1 + (group % 4),
            "topics": ["programacao"] if group % 2 else ["explicacao"],
        }
        for group in range(20)
    ]
    dataset.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    examples, topics = read_personality_training_dataset(dataset)
    assert len(examples) == 20
    assert len({item.group_key for item in examples}) == 20
    assert topics == ("explicacao", "programacao")

    rows[0]["style_value"] = 5
    dataset.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid personality dataset record"):
        read_personality_training_dataset(dataset)


def test_classifier_features_and_shape_are_validated() -> None:
    features = encode_text_features("Olá mundo")
    assert len(features) == 256
    assert abs(sum(features) - 1.0) < 1e-6

    model = LocalPersonalityClassifier(topic_count=2)
    style, topics = model(torch.tensor([features], dtype=torch.float32))
    assert style.shape == (1,)
    assert topics.shape == (1, 2)

    with pytest.raises(ValueError, match="float32"):
        model(torch.ones((1, 256), dtype=torch.float64))
    with pytest.raises(TypeError, match="text"):
        encode_text_features(None)  # type: ignore[arg-type]


def test_personality_checkpoint_round_trip_and_improvement_gate(tmp_path) -> None:
    model = LocalPersonalityClassifier(topic_count=2)
    checkpoint = tmp_path / "personality.pt"
    save_personality_checkpoint(
        model,
        ("explicacao", "programacao"),
        checkpoint,
        seed=1234,
        evaluation={
            "suite": "grouped-personality-classifier-v1",
            "passed": 1,
        },
    )
    assert read_personality_checkpoint_topic_names(checkpoint) == (
        "explicacao",
        "programacao",
    )
    loaded = load_personality_checkpoint(
        LocalPersonalityClassifier(topic_count=2),
        checkpoint,
    )
    assert loaded.seed == 1234
    assert loaded.topic_names == ("explicacao", "programacao")

    assert not save_personality_candidate_if_improved(
        model,
        ("explicacao", "programacao"),
        tmp_path / "rejected.pt",
        seed=1234,
        baseline_style_mae=0.7,
        candidate_style_mae=0.75,
        baseline_topic_accuracy=0.8,
        candidate_topic_accuracy=0.82,
        evaluation={"suite": "grouped-personality-classifier-v1"},
    )
    assert not (tmp_path / "rejected.pt").exists()


def test_personality_checkpoint_does_not_overwrite(tmp_path) -> None:
    model = LocalPersonalityClassifier(topic_count=1)
    checkpoint = tmp_path / "existing.pt"
    save_personality_checkpoint(
        model,
        ("geral",),
        checkpoint,
        seed=1,
        evaluation={"suite": "grouped-personality-classifier-v1"},
    )
    with pytest.raises(FileExistsError, match="already exists"):
        save_personality_checkpoint(
            model,
            ("geral",),
            checkpoint,
            seed=2,
            evaluation={"suite": "grouped-personality-classifier-v1"},
        )
