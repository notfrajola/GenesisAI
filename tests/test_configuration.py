import pytest

from genesis.core.configuration import (
    GenesisConfig,
    load_model_config,
    load_replay_buffer_size,
)
from genesis.core.neural_network import GenesisNetwork


def test_default_model_loads_the_validated_project_configuration() -> None:
    config = load_model_config()

    assert config == GenesisConfig()
    assert GenesisNetwork(config).parameter_count() == 5_178_240


def test_model_configuration_rejects_invalid_dimensions(tmp_path) -> None:
    config_path = tmp_path / "genesis.yaml"
    config_path.write_text(
        "model:\n"
        "  family: byte_level_decoder\n"
        "  vocabulary_size: 256\n"
        "  context_length: 256\n"
        "  d_model: 15\n"
        "  n_heads: 2\n"
        "  layers: 4\n"
        "  ff_multiplier: 4\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="divisible by heads"):
        load_model_config(config_path)


def test_replay_buffer_size_comes_from_project_configuration() -> None:
    assert load_replay_buffer_size() == 10_000
