import json

import pytest

from genesis.core.configuration import GenesisConfig
from genesis.core.neural_network import GenesisNetwork
from genesis.memory.checkpoints import (
    load_summarizer_checkpoint,
    save_candidate_if_improved,
    save_summarizer_checkpoint,
)
from genesis.memory.summarizer import truncate_utf8_bytes
from genesis.memory.training import read_summarizer_dataset


def test_summarizer_dataset_is_validated_and_grouped(tmp_path) -> None:
    dataset = tmp_path / "summaries.jsonl"
    rows = [
        {
            "group_key": f"{group:064x}",
            "source": f"Conteudo original do grupo {group}",
            "summary": f"Resumo {group}",
        }
        for group in range(10)
    ]
    dataset.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    examples = read_summarizer_dataset(dataset)
    assert len(examples) == 10
    assert len({item.group_key for item in examples}) == 10

    rows[0]["group_key"] = "not-a-random-group"
    dataset.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid summarizer dataset record"):
        read_summarizer_dataset(dataset)


def test_utf8_summary_truncation_is_validated() -> None:
    assert truncate_utf8_bytes("abc", 2) == "ab"
    assert truncate_utf8_bytes("mundo", 5) == "mundo"
    with pytest.raises(ValueError, match="positive integer"):
        truncate_utf8_bytes("texto", 0)


def test_summarizer_checkpoint_round_trip_and_improvement_gate(tmp_path) -> None:
    model = GenesisNetwork(GenesisConfig())
    checkpoint = tmp_path / "summarizer.pt"
    save_summarizer_checkpoint(
        model,
        checkpoint,
        seed=1234,
        evaluation={
            "suite": "grouped-byte-summary-v1",
            "baseline_validation_score": 0.2,
            "candidate_validation_score": 0.3,
        },
    )
    loaded = load_summarizer_checkpoint(
        GenesisNetwork(GenesisConfig()),
        checkpoint,
    )
    assert loaded.seed == 1234
    assert loaded.evaluation["candidate_validation_score"] == 0.3

    assert not save_candidate_if_improved(
        model,
        tmp_path / "rejected.pt",
        seed=1234,
        baseline_score=0.3,
        candidate_score=0.25,
        evaluation={"suite": "grouped-byte-summary-v1"},
    )
    assert not (tmp_path / "rejected.pt").exists()


def test_summarizer_checkpoint_does_not_overwrite(tmp_path) -> None:
    model = GenesisNetwork(GenesisConfig())
    checkpoint = tmp_path / "existing.pt"
    save_summarizer_checkpoint(
        model,
        checkpoint,
        seed=1,
        evaluation={"suite": "grouped-byte-summary-v1"},
    )
    with pytest.raises(FileExistsError, match="already exists"):
        save_summarizer_checkpoint(
            model,
            checkpoint,
            seed=2,
            evaluation={"suite": "grouped-byte-summary-v1"},
        )


def test_consolidation_archives_sources_and_restores_them(tmp_path) -> None:
    from genesis.api.conversation_store import ConversationStore

    store = ConversationStore(tmp_path / "consolidation.sqlite3")
    conversation = store.create_conversation("Consolidação")
    first = store.add_user_message(conversation["id"], "Primeiro fato")
    second = store.add_user_message(conversation["id"], "Segundo fato")
    assert first is not None
    assert second is not None
    first_memory = store.list_episodic_memories(limit=10)[1]
    second_memory = store.list_episodic_memories(limit=10)[0]

    consolidated = store.consolidate_episodic_memories(
        [first_memory["id"], second_memory["id"]],
        summary="Resumo consolidado dos dois fatos.",
        checkpoint_id=".venv/summarizer.pt",
    )
    assert consolidated is not None
    assert consolidated["summary"] == "Resumo consolidado dos dois fatos."
    assert consolidated["checkpoint_id"] == ".venv/summarizer.pt"
    assert store.episodic_memory_stats()["items"] == 0
    assert store.episodic_memory_stats()["archived_items"] == 2
    assert len(store.list_semantic_memories()) == 1

    restored = store.restore_semantic_memory(str(consolidated["id"]))
    assert restored is not None
    assert restored["archived_at"] is not None
    assert store.episodic_memory_stats()["items"] == 2
    assert store.list_semantic_memories() == []


def test_consolidation_api_is_blocked_until_summarizer_is_ready(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from genesis.api.main import create_app

    app = create_app(tmp_path / "consolidation-api.sqlite3")
    with TestClient(app) as client:
        status = client.get("/api/status").json()
        assert status["summarizer_status"] == "untrained"
        response = client.post(
            "/api/memory/consolidate",
            json={"memory_ids": ["missing"]},
        )
        assert response.status_code == 503
        assert "não está pronto" in response.json()["detail"]
