from datetime import UTC, datetime, timedelta

import pytest
import torch

from genesis.api.conversation_store import ConversationStore
from genesis.moral.checkpoints import (
    load_moral_checkpoint,
    save_candidate_if_improved,
)
from genesis.moral.features import build_moral_features
from genesis.moral.model import MoralPriorityNetwork
from genesis.moral.training import (
    MoralTrainingExample,
    read_moral_training_dataset,
    train_moral_priority_model,
)


def test_moral_features_use_recency_recurrence_and_correction_review_only() -> None:
    reference = datetime(2026, 1, 31, tzinfo=UTC)
    created = (reference - timedelta(days=30)).isoformat()
    message_features = build_moral_features(
        created_at=created,
        reference_time=reference,
        recurrence_count=3,
        source_kind="message",
        correction_status="approved",
    )
    correction_features = build_moral_features(
        created_at=created,
        reference_time=reference,
        recurrence_count=3,
        source_kind="correction",
        correction_status="approved",
    )
    rejected_features = build_moral_features(
        created_at=created,
        reference_time=reference,
        recurrence_count=3,
        source_kind="correction",
        correction_status="rejected",
    )

    assert message_features == [0.5, 0.5, 0.0, 1.0, 1.0]
    assert correction_features == [0.5, 0.5, 1.0, 1.0, 1.0]
    assert rejected_features == [0.5, 0.5, 1.0, 0.0, 1.0]


def test_moral_assessments_are_audited_and_training_rows_omit_content(
    tmp_path,
) -> None:
    database = tmp_path / "moral.sqlite3"
    store = ConversationStore(database)
    conversation = store.create_conversation("Moral")
    first = store.add_user_message(conversation["id"], "Conteúdo privado")
    second = store.add_user_message(conversation["id"], "Conteúdo privado")
    assert first is not None and second is not None
    memory = next(
        row
        for row in store.list_episodic_memories(limit=10)
        if row["source_id"] == first["id"]
    )

    assessment = store.set_moral_assessment(
        memory["id"], retention_priority=75, sensitive=True
    )
    assert assessment is not None
    assert assessment["retention_priority"] == 75
    assert assessment["sensitive"] is True
    assert assessment["recurrence_count_at_rating"] == 2
    assert len(store.list_moral_feedback_events()) == 1

    unchanged = store.set_moral_assessment(
        memory["id"], retention_priority=75, sensitive=True
    )
    assert unchanged == assessment
    assert len(store.list_moral_feedback_events()) == 1

    updated = store.set_moral_assessment(
        memory["id"], retention_priority=80, sensitive=False
    )
    assert updated is not None
    assert len(store.list_moral_feedback_events()) == 2
    events = store.list_moral_feedback_events()
    assert events[0]["previous_priority"] == 75
    assert events[0]["previous_sensitive"] is True
    assert events[0]["retention_priority"] == 80
    assert events[0]["sensitive"] is False

    training_rows = ConversationStore.read_moral_training_rows(database)
    assert len(training_rows) == 1
    assert training_rows[0]["retention_priority"] == 80
    assert training_rows[0]["group_key"]
    assert "content" not in training_rows[0]
    assert "Conteúdo privado" not in repr(training_rows)
    assert store.get_moral_features(memory["id"])["sensitive"] is False
    assert store.moral_assessment_stats() == {
        "assessed_memories": 1,
        "feedback_events": 2,
    }


def test_moral_network_validates_inputs_and_bounds_output() -> None:
    model = MoralPriorityNetwork()
    output = model(torch.zeros((2, 5), dtype=torch.float32))
    assert output.shape == (2,)
    assert torch.all((output >= 0) & (output <= 1))

    with pytest.raises(ValueError, match="shape"):
        model(torch.zeros((2, 4), dtype=torch.float32))
    with pytest.raises(ValueError, match="between 0 and 1"):
        model(torch.tensor([[0.0, 0.0, 0.0, 0.0, 2.0]]))


def test_offline_training_uses_grouped_validation_and_acceptance_checkpoint(
    tmp_path,
) -> None:
    examples = [
        MoralTrainingExample(
            group_key=f"group-{index}",
            features=(target, 0.0, 0.0, 0.0, 0.0),
            target=target,
        )
        for index, target in enumerate(index / 19 for index in range(20))
    ]
    model, metrics = train_moral_priority_model(
        examples, steps=150, batch_size=8, seed=3
    )

    assert metrics.training_examples + metrics.validation_examples == 20
    assert metrics.candidate_validation_mae < metrics.baseline_validation_mae
    checkpoint = tmp_path / "moral-candidate.pt"
    evaluation = {
        "suite": "moral_priority_grouped_holdout_v1",
        "baseline_validation_mae": metrics.baseline_validation_mae,
        "candidate_validation_mae": metrics.candidate_validation_mae,
        "training_examples": metrics.training_examples,
        "validation_examples": metrics.validation_examples,
        "content_groups": 20,
    }
    assert save_candidate_if_improved(
        model,
        checkpoint,
        seed=3,
        baseline_mae=metrics.baseline_validation_mae,
        candidate_mae=metrics.candidate_validation_mae,
        evaluation=evaluation,
    )
    restored = MoralPriorityNetwork().eval()
    metadata = load_moral_checkpoint(restored, checkpoint)
    assert metadata.evaluation == evaluation
    sample = torch.tensor([[0.25, 0.0, 0.0, 0.0, 0.0]])
    assert torch.equal(model.eval()(sample), restored(sample))
    with pytest.raises(FileExistsError):
        save_candidate_if_improved(
            model,
            checkpoint,
            seed=3,
            baseline_mae=1.0,
            candidate_mae=0.1,
            evaluation=evaluation,
        )


def test_moral_training_rejects_too_little_or_invalid_feedback() -> None:
    with pytest.raises(ValueError, match="at least 20"):
        train_moral_priority_model([])
    examples = [
        MoralTrainingExample("same", (0.0, 0.0, 0.0, 0.0, 0.0), 0.5)
        for _ in range(20)
    ]
    with pytest.raises(ValueError, match="distinct content groups"):
        train_moral_priority_model(examples)


def test_moral_dataset_accepts_only_anonymized_feature_records(tmp_path) -> None:
    dataset = tmp_path / "ratings.jsonl"
    dataset.write_text(
        '{"group_key":"'
        + ("a" * 64)
        + '","features":[0.5,0.0,0.0,0.5,0.0],"target":0.65}\n',
        encoding="utf-8",
    )
    examples = read_moral_training_dataset(dataset)
    assert len(examples) == 1
    assert examples[0].target == 0.65
    assert examples[0].features == (0.5, 0.0, 0.0, 0.5, 0.0)

    dataset.write_text(
        '{"group_key":"'
        + ("a" * 64)
        + '","features":[0.5,0.0,0.0,0.5,0.0],"target":0.65,'
        '"content":"must not be exported"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid Moral dataset record"):
        read_moral_training_dataset(dataset)
