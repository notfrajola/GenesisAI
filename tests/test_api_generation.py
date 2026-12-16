import pytest
import torch
from fastapi.testclient import TestClient

from genesis.api.main import create_app
from genesis.core.checkpoints import save_checkpoint
from genesis.core.configuration import GenesisConfig
from genesis.core.generation import generate_text
from genesis.core.neural_network import GenesisNetwork
from genesis.learning.learning_engine import train_examples


def test_api_generates_and_persists_checkpoint_backed_assistant_message(
    tmp_path, monkeypatch
) -> None:
    torch.manual_seed(37)
    config = GenesisConfig(context_bytes=64, width=32, heads=4, layers=1)
    model = GenesisNetwork(config)
    metrics = train_examples(
        model,
        ["User: A:\nGenesis: Z", "User: B:\nGenesis: Y"],
        steps=400,
    )
    loss_reduction = 1 - metrics.loss_after / metrics.loss_before
    model.eval()
    checkpoint = tmp_path / "model.pt"
    evaluation = {
        "suite": "controlled_generation_v1",
        "cases": 2,
        "passed": 2,
        "loss_reduction": loss_reduction,
    }
    save_checkpoint(model, checkpoint, seed=37, evaluation=evaluation)
    expected = generate_text(model, "User: A:\nGenesis: ")
    monkeypatch.setenv("GENESIS_CHECKPOINT_PATH", str(checkpoint))
    app = create_app(
        tmp_path / "chat.sqlite3",
        model_config=config,
    )

    with TestClient(app) as client:
        status = client.get("/api/status").json()
        assert status["generation_enabled"] is True
        assert status["training_enabled"] is False
        conversation = client.post(
            "/api/conversations", json={"title": "Geração experimental"}
        ).json()
        result = client.post(
            f"/api/conversations/{conversation['id']}/messages",
            json={"content": "A:"},
        )

        assert result.status_code == 201
        payload = result.json()
        assert payload["generation"]["status"] == "generated"
        assert "experimental" in payload["generation"]["reason"]
        assert payload["assistant_message"]["content"] == expected
        assert payload["assistant_message"]["content"].startswith("Z")

        detail = client.get(f"/api/conversations/{conversation['id']}").json()
        assert [message["role"] for message in detail["messages"]] == [
            "user",
            "assistant",
        ]
        summary = client.get("/api/dashboard/summary").json()
        assert summary["core"]["generation_enabled"] is True
        assert summary["core"]["parameter_count"] == model.parameter_count()


def test_api_does_not_fall_back_when_configured_checkpoint_is_missing(tmp_path) -> None:
    app = create_app(
        tmp_path / "chat.sqlite3",
        checkpoint_path=tmp_path / "missing.pt",
        model_config=GenesisConfig(context_bytes=8, width=16, heads=2, layers=1),
    )

    with pytest.raises(FileNotFoundError), TestClient(app):
        pass


def test_api_rejects_checkpoint_without_controlled_evaluation(tmp_path) -> None:
    config = GenesisConfig(context_bytes=8, width=16, heads=2, layers=1)
    checkpoint = tmp_path / "unvalidated.pt"
    save_checkpoint(GenesisNetwork(config), checkpoint, seed=1)
    app = create_app(
        tmp_path / "chat.sqlite3",
        checkpoint_path=checkpoint,
        model_config=config,
    )

    with pytest.raises(ValueError, match="controlled-generation evaluation"), TestClient(app):
        pass
