import pytest
import torch

from genesis.core.generation import MAX_GENERATED_BYTES, generate_text
from genesis.core.neural_network import GenesisConfig, GenesisNetwork
from genesis.learning.learning_engine import train_examples


def test_greedy_generation_uses_the_learned_prompt_condition(tmp_path) -> None:
    torch.manual_seed(1234)
    model = GenesisNetwork(
        GenesisConfig(context_bytes=64, width=32, heads=4, layers=1)
    )
    train_examples(
        model,
        ["User: A:\nGenesis: Z", "User: B:\nGenesis: Y"],
        steps=400,
    )

    assert generate_text(model, "User: A:\nGenesis: ", max_new_bytes=1) == "Z"
    assert generate_text(model, "User: B:\nGenesis: ", max_new_bytes=1) == "Y"
    assert model.training


@pytest.mark.parametrize(
    "prompt,max_new_bytes",
    [
        ("", 1),
        ("A:", 0),
        ("A:", MAX_GENERATED_BYTES + 1),
    ],
)
def test_generation_rejects_empty_prompts_and_unbounded_lengths(
    prompt: str, max_new_bytes: int
) -> None:
    model = GenesisNetwork(
        GenesisConfig(context_bytes=8, width=16, heads=2, layers=1)
    )

    with pytest.raises(ValueError):
        generate_text(model, prompt, max_new_bytes=max_new_bytes)
