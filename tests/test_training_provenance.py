import sqlite3

import pytest
from fastapi.testclient import TestClient

from genesis.api.conversation_store import ConversationStore
from genesis.api.main import create_app


def test_explicit_correction_creates_reviewable_provenance_event(tmp_path) -> None:
    store = ConversationStore(tmp_path / "provenance.sqlite3")
    conversation = store.create_conversation("Proveniencia")
    source_user = store.add_user_message(
        conversation["id"], "Qual o codigo da caixa azul?"
    )
    assert source_user is not None
    prompt = "User: Qual o codigo da caixa azul?\nGenesis: "
    assistant = store.add_assistant_message(
        conversation["id"],
        "ZETA-18",
        prompt_snapshot=prompt,
        reply_to_message_id=source_user["id"],
    )
    assert assistant is not None

    correction = store.add_correction(assistant["id"], "ZETA-17")
    assert correction is not None
    assert correction["status"] == "recorded_not_trained"
    assert correction["training_event_status"] == "pending_review"

    [event] = store.list_training_events(status="pending_review")
    assert event["source_kind"] == "explicit_correction"
    assert event["source_user_message_id"] == source_user["id"]
    assert event["source_assistant_message_id"] == assistant["id"]
    assert event["prompt_snapshot"] == prompt
    assert event["target_text"] == "ZETA-17"
    assert event["correction_id"] == correction["id"]

    reviewed = store.review_training_event(event["id"], "approved")
    assert reviewed is not None
    assert reviewed["status"] == "approved"
    assert reviewed["reviewed_at"] is not None
    with pytest.raises(ValueError, match="pending review"):
        store.review_training_event(event["id"], "rejected")


def test_events_without_saved_model_context_are_not_eligible(tmp_path) -> None:
    store = ConversationStore(tmp_path / "ineligible.sqlite3")
    conversation = store.create_conversation("Sem contexto")
    assistant = store.add_assistant_message(conversation["id"], "Resposta antiga")
    assert assistant is not None

    correction = store.add_correction(assistant["id"], "Resposta corrigida")
    assert correction is not None
    assert correction["training_event_status"] == "ineligible"
    [event] = store.list_training_events(status="ineligible")
    assert event["prompt_snapshot"] is None
    assert event["source_user_message_id"] is None
    with pytest.raises(ValueError, match="pending review"):
        store.review_training_event(event["id"], "approved")


def test_assistant_provenance_must_reference_a_user_message_in_same_chat(
    tmp_path,
) -> None:
    store = ConversationStore(tmp_path / "invalid-source.sqlite3")
    first = store.create_conversation("Primeira")
    second = store.create_conversation("Segunda")
    source = store.add_user_message(first["id"], "Pergunta")
    assert source is not None

    with pytest.raises(ValueError, match="same conversation"):
        store.add_assistant_message(
            second["id"],
            "Resposta",
            prompt_snapshot="User: Pergunta\nGenesis: ",
            reply_to_message_id=source["id"],
        )


def test_existing_corrections_are_migrated_as_ineligible(tmp_path) -> None:
    database_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY, title TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
                role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE corrections (
                id TEXT PRIMARY KEY, message_id TEXT NOT NULL,
                corrected_content TEXT NOT NULL, created_at TEXT NOT NULL
            );
            INSERT INTO conversations VALUES (
                'conversation-1', 'Antiga', '2026-01-01', '2026-01-01'
            );
            INSERT INTO messages VALUES (
                'assistant-1', 'conversation-1', 'assistant', 'Resposta antiga',
                '2026-01-01'
            );
            INSERT INTO corrections VALUES (
                'correction-1', 'assistant-1', 'Correção antiga', '2026-01-02'
            );
            """
        )

    store = ConversationStore(database_path)

    [event] = store.list_training_events()
    assert event["correction_id"] == "correction-1"
    assert event["status"] == "ineligible"
    assert event["prompt_snapshot"] is None


def test_training_event_review_api_requires_explicit_approval(tmp_path) -> None:
    app = create_app(tmp_path / "review-api.sqlite3")
    with TestClient(app) as client:
        conversation = client.post(
            "/api/conversations", json={"title": "Revisao"}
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
        assert assistant is not None
        correction = client.post(
            f"/api/messages/{assistant['id']}/corrections",
            json={"content": "Resposta corrigida"},
        ).json()

        assert correction["training_event_status"] == "pending_review"
        events = client.get("/api/training-events?status=pending_review").json()
        assert len(events) == 1
        assert events[0]["target_text"] == "Resposta corrigida"
        assert client.get("/api/status").json()["training_enabled"] is False

        approved = client.post(
            f"/api/training-events/{events[0]['id']}/review",
            json={"decision": "approved"},
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "approved"
        repeated_review = client.post(
            f"/api/training-events/{events[0]['id']}/review",
            json={"decision": "rejected"},
        )
        assert repeated_review.status_code == 409
