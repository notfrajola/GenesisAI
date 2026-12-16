import pytest
import torch

from genesis.core.checkpoints import load_checkpoint, save_checkpoint
from genesis.core.neural_network import GenesisConfig, GenesisNetwork


def _small_model() -> GenesisNetwork:
    return GenesisNetwork(GenesisConfig(context_bytes=8, width=16, heads=2, layers=1))


def test_checkpoint_restores_model_and_optimizer_state(tmp_path) -> None:
    torch.manual_seed(123)
    model = _small_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    inputs = torch.tensor([[65, 66, 67]], dtype=torch.long)
    model(inputs).sum().backward()
    optimizer.step()
    expected_logits = model(inputs).detach()
    checkpoint = tmp_path / "nested" / "model.pt"

    evaluation = {
        "suite": "controlled_generation_v1",
        "cases": 2,
        "passed": 2,
    }
    saved = save_checkpoint(
        model,
        checkpoint,
        seed=123,
        optimizer=optimizer,
        evaluation=evaluation,
    )
    restored = _small_model()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.001)
    loaded = load_checkpoint(restored, checkpoint, optimizer=restored_optimizer)

    torch.testing.assert_close(restored(inputs), expected_logits, rtol=0, atol=0)
    assert loaded.seed == saved.seed == 123
    assert loaded.created_at == saved.created_at
    assert loaded.optimizer_state_included
    assert loaded.evaluation == evaluation
    assert restored_optimizer.state_dict()["state"]


def test_checkpoint_rejects_overwrite_and_architecture_mismatch(tmp_path) -> None:
    checkpoint = tmp_path / "model.pt"
    model = _small_model()
    save_checkpoint(model, checkpoint, seed=1)

    with pytest.raises(FileExistsError):
        save_checkpoint(model, checkpoint, seed=2)
    with pytest.raises(ValueError, match="architecture"):
        load_checkpoint(
            GenesisNetwork(
                GenesisConfig(context_bytes=9, width=16, heads=2, layers=1)
            ),
            checkpoint,
        )


def test_checkpoint_requires_optimizer_state_when_restoring_optimizer(tmp_path) -> None:
    checkpoint = tmp_path / "model.pt"
    model = _small_model()
    save_checkpoint(model, checkpoint, seed=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    with pytest.raises(ValueError, match="optimizer state"):
        load_checkpoint(model, checkpoint, optimizer=optimizer)
