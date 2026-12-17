import pytest
from fastapi.testclient import TestClient

from genesis.api.main import create_app
from genesis.moral.checkpoints import save_moral_checkpoint
from genesis.moral.constants import MORAL_VALIDATION_SUITE
from genesis.moral.model import MoralPriorityNetwork


def _create_episode(client: TestClient) -> str:
    conversation = client.post(
        "/api/conversations", json={"title": "Avaliação Moral"}
    ).json()
    message = client.post(
        f"/api/conversations/{conversation['id']}/messages",
        json={"content": "Memória para avaliação"},
    ).json()["message"]
    memories = client.get("/api/episodic-memories").json()
    return next(
        memory["id"] for memory in memories if memory["source_id"] == message["id"]
    )


def test_moral_api_collects_explicit_feedback_without_untrained_scores(
    tmp_path,
) -> None:
    app = create_app(tmp_path / "moral-api.sqlite3")
    with TestClient(app) as client:
        memory_id = _create_episode(client)
        assert client.get("/api/status").json()["moral_evaluator_status"] == "untrained"
        assert (
            client.get(f"/api/episodic-memories/{memory_id}/moral-priority").status_code
            == 503
        )
        assert (
            client.put(
                f"/api/episodic-memories/{memory_id}/moral-assessment",
                json={"retention_priority": 101, "sensitive": False},
            ).status_code
            == 422
        )

        response = client.put(
            f"/api/episodic-memories/{memory_id}/moral-assessment",
            json={"retention_priority": 65, "sensitive": True},
        )
        assert response.status_code == 200
        assert response.json()["retention_priority"] == 65
        assert response.json()["sensitive"] is True
        audit = client.get("/api/moral-feedback-events").json()
        assert len(audit) == 1
        assert audit[0]["previous_priority"] is None

        summary = client.get("/api/dashboard/summary").json()
        assert summary["moral"] == {
            "status": "untrained",
            "assessed_memories": 1,
            "feedback_events": 1,
            "independent_model": True,
            "can_delete_memories": False,
        }


def test_moral_score_from_validated_model_is_only_a_recommendation(
    tmp_path, monkeypatch
) -> None:
    import genesis.api.main as api_module

    monkeypatch.setattr(api_module, "load_moral_enabled", lambda: True)
    checkpoint = tmp_path / "moral.pt"
    save_moral_checkpoint(
        MoralPriorityNetwork(),
        checkpoint,
        seed=5,
        evaluation={
            "suite": MORAL_VALIDATION_SUITE,
            "baseline_validation_mae": 0.4,
            "candidate_validation_mae": 0.2,
            "training_examples": 16,
            "validation_examples": 4,
            "content_groups": 20,
        },
    )
    app = create_app(
        tmp_path / "moral-ready.sqlite3",
        moral_checkpoint_path=checkpoint,
    )
    with TestClient(app) as client:
        memory_id = _create_episode(client)
        client.put(
            f"/api/episodic-memories/{memory_id}/moral-assessment",
            json={"retention_priority": 65, "sensitive": True},
        )
        before = app.state.conversation_store.episodic_memory_stats()
        response = client.get(
            f"/api/episodic-memories/{memory_id}/moral-priority"
        )
        after = app.state.conversation_store.episodic_memory_stats()

        assert client.get("/api/status").json()["moral_evaluator_status"] == "ready"
        assert response.status_code == 200
        result = response.json()
        assert 0 <= result["retention_priority"] <= 100
        assert result["sensitive"] is True
        assert result["review_required"] is True
        assert result["action_taken"] is False
        assert result["model_version"] == "moral_priority_v1"
        assert before == after


def test_moral_checkpoint_requires_explicit_enablement(tmp_path) -> None:
    checkpoint = tmp_path / "moral.pt"
    save_moral_checkpoint(
        MoralPriorityNetwork(),
        checkpoint,
        seed=1,
        evaluation={
            "suite": MORAL_VALIDATION_SUITE,
            "baseline_validation_mae": 0.4,
            "candidate_validation_mae": 0.2,
            "training_examples": 16,
            "validation_examples": 4,
            "content_groups": 20,
        },
    )
    app = create_app(
        tmp_path / "moral-disabled.sqlite3",
        moral_checkpoint_path=checkpoint,
    )

    with pytest.raises(ValueError, match="moral.enabled"), TestClient(app):
        pass
