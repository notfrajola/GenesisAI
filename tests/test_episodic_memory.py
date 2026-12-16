import pytest
from fastapi.testclient import TestClient

from genesis.api.conversation_store import ConversationStore
from genesis.api.main import create_app


def test_messages_and_corrections_are_persisted_as_retrievable_episodes(
    tmp_path,
) -> None:
    database = tmp_path / "episodic.sqlite3"
    store = ConversationStore(database)
    conversation = store.create_conversation("Memória")
    user_message = store.add_user_message(conversation["id"], "Qual é a capital?")
    assert user_message is not None
    assistant_message = store.add_assistant_message(
        conversation["id"], "Resposta experimental"
    )
    assert assistant_message is not None
    correction = store.add_correction(
        assistant_message["id"], "Resposta corrigida"
    )
    assert correction is not None

    memories = store.list_episodic_memories(limit=10)
    assert {memory["content"] for memory in memories} == {
        "Qual é a capital?",
        "Resposta experimental",
        "Resposta corrigida",
    }
    assert {memory["source_kind"] for memory in memories} == {
        "message",
        "correction",
    }
    assert store.episodic_memory_stats() == {
        "items": 3,
        "bytes": sum(
            len(text.encode("utf-8"))
            for text in (
                "Qual é a capital?",
                "Resposta experimental",
                "Resposta corrigida",
            )
        ),
        "archived_items": 0,
        "archived_bytes": 0,
        "active_limit": 10_000,
    }

    reopened = ConversationStore(database)
    persisted = reopened.list_episodic_memories(limit=10)
    assert {memory["id"] for memory in persisted} == {
        memory["id"] for memory in memories
    }
    assert reopened.episodic_memory_stats()["items"] == 3


def test_legacy_messages_and_corrections_are_backfilled_once(tmp_path) -> None:
    database = tmp_path / "migration.sqlite3"
    store = ConversationStore(database)
    conversation = store.create_conversation("Legado")
    user_message = store.add_user_message(conversation["id"], "Mensagem antiga")
    assert user_message is not None
    assistant_message = store.add_assistant_message(
        conversation["id"], "Resposta antiga"
    )
    assert assistant_message is not None
    store.add_correction(assistant_message["id"], "Correção antiga")

    with store._connection() as connection:
        connection.execute("DROP TABLE episodic_memories")

    migrated = ConversationStore(database)
    assert migrated.episodic_memory_stats()["items"] == 3
    first_ids = {
        memory["id"] for memory in migrated.list_episodic_memories(limit=10)
    }
    reopened = ConversationStore(database)
    second_ids = {
        memory["id"] for memory in reopened.list_episodic_memories(limit=10)
    }
    assert second_ids == first_ids
    assert reopened.episodic_memory_stats()["items"] == 3


def test_episodic_memory_api_paginates_and_updates_dashboard(tmp_path) -> None:
    app = create_app(tmp_path / "episodic-api.sqlite3")
    with TestClient(app) as client:
        conversation = client.post(
            "/api/conversations", json={"title": "API"}
        ).json()
        message = client.post(
            f"/api/conversations/{conversation['id']}/messages",
            json={"content": "Mensagem persistida"},
        ).json()["message"]
        assistant = app.state.conversation_store.add_assistant_message(
            conversation["id"], "Resposta local"
        )
        assert assistant is not None
        correction = client.post(
            f"/api/messages/{assistant['id']}/corrections",
            json={"content": "Alvo corrigido"},
        )
        assert correction.status_code == 201

        page = client.get("/api/episodic-memories?limit=2&offset=0")
        next_page = client.get("/api/episodic-memories?limit=2&offset=2")
        assert page.status_code == next_page.status_code == 200
        assert len(page.json()) == 2
        assert len(next_page.json()) == 1
        expected_bytes = (
            len(b"Mensagem persistida")
            + len(b"Resposta local")
            + len(b"Alvo corrigido")
        )
        assert sum(
            len(item["content"].encode("utf-8"))
            for item in page.json() + next_page.json()
        ) == expected_bytes

        summary = client.get("/api/dashboard/summary").json()
        assert summary["memory"]["episodic"] == {
            "status": "available",
            "items": 3,
            "bytes": expected_bytes,
            "archived_items": 0,
            "archived_bytes": 0,
            "active_limit": 10_000,
        }
        assert client.get("/api/status").json()["training_enabled"] is False
        assert message["content"] == "Mensagem persistida"


def test_episodic_memory_validates_pagination(tmp_path) -> None:
    store = ConversationStore(tmp_path / "limits.sqlite3")
    with pytest.raises(ValueError, match="between 1 and 500"):
        store.list_episodic_memories(limit=0)
    with pytest.raises(ValueError, match="nonnegative integer"):
        store.list_episodic_memories(offset=-1)


def test_disabling_memory_capture_does_not_backfill_during_disabled_period(
    tmp_path,
) -> None:
    database = tmp_path / "disabled.sqlite3"
    disabled_store = ConversationStore(database, episodic_memory_enabled=False)
    conversation = disabled_store.create_conversation("Privado")
    message = disabled_store.add_user_message(conversation["id"], "Sem indexação")
    assert message is not None
    assert disabled_store.episodic_memory_stats()["items"] == 0

    enabled_store = ConversationStore(database, episodic_memory_enabled=True)
    assert enabled_store.episodic_memory_stats()["items"] == 0
    new_message = enabled_store.add_user_message(conversation["id"], "Indexada")
    assert new_message is not None
    assert enabled_store.episodic_memory_stats()["items"] == 1
