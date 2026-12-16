import pytest
from fastapi.testclient import TestClient

from genesis.api.conversation_store import ConversationStore
from genesis.api.main import create_app


def _create_reviewable_event(store: ConversationStore, title: str) -> str:
    conversation = store.create_conversation(title)
    user_message = store.add_user_message(conversation["id"], f"Pergunta {title}")
    assert user_message is not None
    assistant = store.add_assistant_message(
        conversation["id"],
        "Resposta original",
        prompt_snapshot=f"User: Pergunta {title}\nGenesis: ",
        reply_to_message_id=user_message["id"],
    )
    assert assistant is not None
    correction = store.add_correction(assistant["id"], f"Alvo {title}")
    assert correction is not None
    return correction["training_event_id"]


def test_only_approved_events_enter_bounded_replay_buffer(tmp_path) -> None:
    path = tmp_path / "replay.sqlite3"
    store = ConversationStore(path, replay_buffer_capacity=2)
    first = _create_reviewable_event(store, "um")
    second = _create_reviewable_event(store, "dois")
    rejected = _create_reviewable_event(store, "rejeitado")

    assert store.list_replay_examples() == []
    assert store.review_training_event(first, "approved")["replay_buffered"] is True
    assert store.review_training_event(second, "approved")["replay_buffered"] is True
    assert store.review_training_event(rejected, "rejected")["replay_buffered"] is False
    assert [
        item["training_event_id"] for item in store.list_replay_examples()
    ] == [first, second]

    third = _create_reviewable_event(store, "tres")
    store.review_training_event(third, "approved")
    replay = store.list_replay_examples()
    assert [item["training_event_id"] for item in replay] == [second, third]
    assert len(replay) == 2

    reopened = ConversationStore(path, replay_buffer_capacity=2)
    assert [
        item["training_event_id"] for item in reopened.list_replay_examples()
    ] == [second, third]


def test_replay_buffer_rejects_invalid_capacity_and_limits(tmp_path) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ConversationStore(tmp_path / "invalid.sqlite3", replay_buffer_capacity=0)

    store = ConversationStore(tmp_path / "limits.sqlite3", replay_buffer_capacity=2)
    with pytest.raises(ValueError, match="between 1 and 2"):
        store.list_replay_examples(limit=3)


def test_review_api_exposes_only_approved_replay_examples(tmp_path) -> None:
    app = create_app(tmp_path / "replay-api.sqlite3")
    with TestClient(app) as client:
        conversation = client.post(
            "/api/conversations", json={"title": "Replay"}
        ).json()
        user_message = client.post(
            f"/api/conversations/{conversation['id']}/messages",
            json={"content": "Pergunta"},
        ).json()["message"]
        assistant = app.state.conversation_store.add_assistant_message(
            conversation["id"],
            "Resposta",
            prompt_snapshot="User: Pergunta\nGenesis: ",
            reply_to_message_id=user_message["id"],
        )
        correction = app.state.conversation_store.add_correction(
            assistant["id"], "Resposta corrigida"
        )
        event_id = correction["training_event_id"]

        assert client.get("/api/replay-buffer").json() == []
        approved = client.post(
            f"/api/training-events/{event_id}/review",
            json={"decision": "approved"},
        )
        assert approved.status_code == 200
        assert approved.json()["replay_buffered"] is True
        replay = client.get("/api/replay-buffer").json()
        assert len(replay) == 1
        assert replay[0]["training_event_id"] == event_id
        assert replay[0]["prompt_snapshot"] == "User: Pergunta\nGenesis: "
        assert replay[0]["target_text"] == "Resposta corrigida"
        summary = client.get("/api/dashboard/summary").json()
        assert summary["learning"]["replay_buffer"]["items"] == 1
        assert summary["learning"]["replay_buffer"]["capacity"] == 10_000
        assert client.get("/api/status").json()["training_enabled"] is False
