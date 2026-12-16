import pytest
from fastapi.testclient import TestClient

from genesis.api.conversation_store import (
    ConversationStore,
    EpisodicMemoryStateError,
)
from genesis.api.main import create_app


def _add_message(store: ConversationStore, content: str) -> dict[str, str]:
    conversation = store.create_conversation(content)
    message = store.add_user_message(conversation["id"], content)
    assert message is not None
    return message


def test_active_limit_archives_oldest_and_restoration_is_reversible(
    tmp_path,
) -> None:
    store = ConversationStore(
        tmp_path / "retention.sqlite3",
        active_episode_limit=2,
    )
    first = _add_message(store, "primeiro")
    second = _add_message(store, "segundo")
    third = _add_message(store, "terceiro")

    active = store.list_episodic_memories(limit=10)
    assert {memory["source_id"] for memory in active} == {
        second["id"],
        third["id"],
    }
    assert store.episodic_memory_stats() == {
        "items": 2,
        "bytes": len(b"segundo") + len(b"terceiro"),
        "archived_items": 1,
        "archived_bytes": len(b"primeiro"),
        "active_limit": 2,
    }
    archived = store.list_episodic_memories(
        limit=10,
        include_archived=True,
    )
    archived_first = next(item for item in archived if item["source_id"] == first["id"])
    assert archived_first["content"] == "primeiro"
    assert archived_first["archived_at"] is not None

    restored = store.restore_episodic_memory(archived_first["id"])
    assert restored is not None
    assert restored["archived_at"] is None

    all_memories = store.list_episodic_memories(limit=10, include_archived=True)
    by_source = {memory["source_id"]: memory for memory in all_memories}
    assert by_source[first["id"]]["archived_at"] is None
    assert by_source[second["id"]]["archived_at"] is not None
    assert by_source[third["id"]]["archived_at"] is None
    assert {memory["content"] for memory in all_memories} == {
        "primeiro",
        "segundo",
        "terceiro",
    }

    events = store.list_memory_retention_events(limit=10)
    assert len(events) == 3
    assert {event["action"] for event in events} == {"archived", "restored"}
    assert all(event["policy_version"] == "active_limit_fifo_v1" for event in events)
    assert any(event["actor"] == "user" for event in events)
    assert any(event["actor"] == "retention_policy" for event in events)


def test_retention_rejects_invalid_limit_and_invalid_restore(tmp_path) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ConversationStore(tmp_path / "invalid.sqlite3", active_episode_limit=0)

    store = ConversationStore(tmp_path / "restore.sqlite3")
    message = _add_message(store, "ativo")
    memory = store.list_episodic_memories(limit=1)[0]
    with pytest.raises(EpisodicMemoryStateError, match="already active"):
        store.restore_episodic_memory(memory["id"])
    assert store.restore_episodic_memory("missing-memory") is None
    assert store.list_memory_retention_events() == []
    assert message["content"] == "ativo"


def test_retention_api_lists_archived_memories_and_restores_them(tmp_path) -> None:
    app = create_app(tmp_path / "retention-api.sqlite3")
    with TestClient(app) as client:
        store = app.state.conversation_store
        store.active_episode_limit = 1
        conversation = client.post(
            "/api/conversations", json={"title": "Retenção"}
        ).json()
        first = client.post(
            f"/api/conversations/{conversation['id']}/messages",
            json={"content": "antiga"},
        ).json()["message"]
        client.post(
            f"/api/conversations/{conversation['id']}/messages",
            json={"content": "recente"},
        )

        assert len(client.get("/api/episodic-memories").json()) == 1
        archived_page = client.get(
            "/api/episodic-memories?include_archived=true"
        )
        assert archived_page.status_code == 200
        archived = next(
            item for item in archived_page.json() if item["content"] == "antiga"
        )
        restored = client.post(
            f"/api/episodic-memories/{archived['id']}/restore"
        )
        assert restored.status_code == 200
        assert restored.json()["archived_at"] is None
        events = client.get("/api/memory-retention-events").json()
        assert len(events) == 3
        assert any(
            event["episodic_memory_id"] == archived["id"]
            and event["action"] == "restored"
            for event in events
        )
        assert client.get("/api/status").json()["training_enabled"] is False
        assert first["content"] == "antiga"
