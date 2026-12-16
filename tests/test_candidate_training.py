import json

import pytest
import torch

from genesis.api.conversation_store import (
    ConversationStore,
    read_approved_replay_examples,
)
from genesis.core.checkpoints import save_checkpoint
from genesis.core.neural_network import GenesisConfig, GenesisNetwork
from genesis.learning.candidate_training import (
    candidate_is_acceptable,
    load_validation_examples,
    mean_validation_loss,
    require_held_out_prompts,
    save_candidate_if_acceptable,
)
from genesis.learning.learning_engine import (
    evaluate_prompt_targets,
    train_prompt_targets,
)


def _small_model() -> GenesisNetwork:
    return GenesisNetwork(GenesisConfig(context_bytes=8, width=16, heads=2, layers=1))


def _create_reviewable_event(store: ConversationStore, prompt: str) -> str:
    conversation = store.create_conversation(prompt)
    user_message = store.add_user_message(conversation["id"], prompt)
    assert user_message is not None
    assistant = store.add_assistant_message(
        conversation["id"],
        "Resposta original",
        prompt_snapshot=prompt,
        reply_to_message_id=user_message["id"],
    )
    assert assistant is not None
    correction = store.add_correction(assistant["id"], "Alvo corrigido")
    assert correction is not None
    store.review_training_event(correction["training_event_id"], "approved")
    return correction["training_event_id"]


def test_prompt_target_evaluation_scores_only_target_bytes() -> None:
    model = _small_model()
    model.train()
    prompt, target = "AB", "C"

    measured = evaluate_prompt_targets(model, [(prompt, target)])
    tokens = torch.tensor([[65, 66, 67]], dtype=torch.long)
    with torch.inference_mode():
        expected = torch.nn.functional.cross_entropy(
            model(tokens[:, :-1])[:, 1, :],
            tokens[:, 2],
        ).item()

    assert measured == pytest.approx([expected])
    assert model.training


def test_prompt_target_training_reduces_loss_on_approved_example() -> None:
    torch.manual_seed(7)
    model = _small_model()
    metrics = train_prompt_targets(
        model, [("Q:", "Z")], steps=12, batch_size=1, seed=7
    )

    assert metrics.loss_after < metrics.loss_before
    assert evaluate_prompt_targets(model, [("Q:", "Z")])[0] == pytest.approx(
        metrics.loss_after
    )


def test_replay_reader_returns_only_approved_examples_without_initializing_store(
    tmp_path,
) -> None:
    database = tmp_path / "conversations.sqlite3"
    store = ConversationStore(database, replay_buffer_capacity=2)
    _create_reviewable_event(store, "prompt aprovado")

    examples = read_approved_replay_examples(database, limit=2)

    assert len(examples) == 1
    assert examples[0]["prompt_snapshot"] == "prompt aprovado"
    assert examples[0]["target_text"] == "Alvo corrigido"
    with pytest.raises(FileNotFoundError):
        read_approved_replay_examples(tmp_path / "missing.sqlite3", limit=2)


def test_validation_jsonl_rejects_duplicate_and_invalid_records(tmp_path) -> None:
    validation = tmp_path / "validation.jsonl"
    validation.write_text(
        "\ufeff" + json.dumps({"prompt": "pergunta", "target": "alvo"}) + "\n",
        encoding="utf-8",
    )
    assert load_validation_examples(validation) == [("pergunta", "alvo")]

    validation.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "repetido", "target": "um"}),
                json.dumps({"prompt": "repetido", "target": "um"}),
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate validation"):
        load_validation_examples(validation)

    validation.write_text('{"prompt": "sem alvo"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must contain"):
        load_validation_examples(validation)


def test_validation_prompts_must_not_overlap_with_replay() -> None:
    with pytest.raises(ValueError, match="distinct"):
        require_held_out_prompts([("prompt usado", "alvo")], [("prompt usado", "outro")])

    require_held_out_prompts([("prompt usado", "alvo")], [("prompt novo", "resposta")])


def test_candidate_acceptance_rejects_validation_regression() -> None:
    assert candidate_is_acceptable([1.0], [1.0 + 1e-6])
    assert not candidate_is_acceptable([1.0], [1.001])
    assert not candidate_is_acceptable([1.0, 3.0], [2.5, 0.5])
    with pytest.raises(ValueError, match="must match"):
        candidate_is_acceptable([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        mean_validation_loss([float("nan")])


def test_rejected_candidate_is_not_saved_and_baseline_is_unchanged(tmp_path) -> None:
    model = _small_model()
    baseline = tmp_path / "baseline.pt"
    candidate = tmp_path / "candidate.pt"
    save_checkpoint(model, baseline, seed=3)
    baseline_before = baseline.read_bytes()

    accepted = save_candidate_if_acceptable(
        model,
        candidate,
        seed=4,
        baseline_losses=[1.0],
        candidate_losses=[1.1],
        evaluation={"suite": "test"},
    )

    assert not accepted
    assert not candidate.exists()
    assert baseline.read_bytes() == baseline_before
