import pytest

from genesis.core.configuration import (
    GenesisConfig,
    load_active_episode_limit,
    load_entity_extractor_settings,
    load_episodic_memory_enabled,
    load_evolution_settings,
    load_model_config,
    load_moral_enabled,
    load_personality_classifier_settings,
    load_personality_settings,
    load_replay_buffer_size,
    load_summarizer_settings,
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


def test_episodic_memory_setting_is_a_validated_boolean(tmp_path) -> None:
    config_path = tmp_path / "memory.yaml"
    config_path.write_text("memory:\n  episodic_enabled: false\n", encoding="utf-8")

    assert load_episodic_memory_enabled() is True
    assert load_episodic_memory_enabled(config_path) is False

    config_path.write_text(
        "memory:\n  episodic_enabled: not-a-boolean\n",
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="must be a boolean"):
        load_episodic_memory_enabled(config_path)


def test_active_episode_limit_is_validated_from_configuration(tmp_path) -> None:
    config_path = tmp_path / "retention.yaml"
    config_path.write_text(
        "memory:\n  episodic_enabled: true\n  active_episode_limit: 12\n",
        encoding="utf-8",
    )
    assert load_active_episode_limit() == 10_000
    assert load_active_episode_limit(config_path) == 12

    config_path.write_text(
        "memory:\n  episodic_enabled: true\n  active_episode_limit: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="positive integer"):
        load_active_episode_limit(config_path)


def test_moral_configuration_keeps_model_independent_and_non_destructive(
    tmp_path,
) -> None:
    config_path = tmp_path / "moral.yaml"
    config_path.write_text(
        "moral:\n"
        "  enabled: true\n"
        "  independent_model: true\n"
        "  can_delete_memories: false\n",
        encoding="utf-8",
    )
    assert load_moral_enabled() is False
    assert load_moral_enabled(config_path) is True

    config_path.write_text(
        "moral:\n"
        "  enabled: true\n"
        "  independent_model: false\n"
        "  can_delete_memories: false\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="remain independent"):
        load_moral_enabled(config_path)

    config_path.write_text(
        "moral:\n"
        "  enabled: true\n"
        "  independent_model: true\n"
        "  can_delete_memories: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not be allowed to delete"):
        load_moral_enabled(config_path)


def test_personality_configuration_validates_latent_scale_and_inertia(
    tmp_path,
) -> None:
    config_path = tmp_path / "personality.yaml"
    config_path.write_text(
        "personality:\n"
        "  enabled: false\n"
        "  preference_scale_min: 1\n"
        "  preference_scale_max: 4\n"
        "  high_inertia: true\n"
        "  minimum_consistent_signals: 10\n"
        "  minimum_signal_confidence: 0.7\n"
        "  hysteresis_margin: 0.2\n",
        encoding="utf-8",
    )
    settings = load_personality_settings()
    assert settings == load_personality_settings(config_path)
    assert settings.minimum_consistent_signals == 10
    assert settings.minimum_signal_confidence == 0.7
    assert settings.hysteresis_margin == 0.2

    config_path.write_text(
        "personality:\n"
        "  enabled: false\n"
        "  preference_scale_min: 0\n"
        "  preference_scale_max: 4\n"
        "  high_inertia: true\n"
        "  minimum_consistent_signals: 10\n"
        "  minimum_signal_confidence: 0.7\n"
        "  hysteresis_margin: 0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="scale must remain 1 through 4"):
        load_personality_settings(config_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("minimum_consistent_signals", 0, "positive integer"),
        ("minimum_consistent_signals", 1.5, "positive integer"),
        ("minimum_consistent_signals", True, "positive integer"),
        ("minimum_signal_confidence", 0, "greater than 0 and at most 1"),
        ("minimum_signal_confidence", 1.1, "greater than 0 and at most 1"),
        ("minimum_signal_confidence", True, "greater than 0 and at most 1"),
        ("hysteresis_margin", 0, "greater than 0 and at most 1"),
        ("hysteresis_margin", 1.1, "greater than 0 and at most 1"),
        ("hysteresis_margin", True, "greater than 0 and at most 1"),
    ],
)
def test_personality_update_thresholds_are_validated(
    tmp_path, field: str, value: object, message: str
) -> None:
    config_path = tmp_path / "personality-thresholds.yaml"
    settings = {
        "enabled": "false",
        "preference_scale_min": "1",
        "preference_scale_max": "4",
        "high_inertia": "true",
        "minimum_consistent_signals": "10",
        "minimum_signal_confidence": "0.7",
        "hysteresis_margin": "0.2",
    }
    settings[field] = str(value)
    config_path.write_text(
        "personality:\n"
        + "".join(f"  {key}: {setting}\n" for key, setting in settings.items()),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_personality_settings(config_path)


def test_summarizer_configuration_keeps_model_independent_and_non_consolidating(
    tmp_path,
) -> None:
    config_path = tmp_path / "summarizer.yaml"
    config_path.write_text(
        "summarizer:\n"
        "  enabled: false\n"
        "  independent_model: true\n"
        "  can_consolidate_memories: false\n",
        encoding="utf-8",
    )
    assert load_summarizer_settings() == load_summarizer_settings(config_path)

    config_path.write_text(
        "summarizer:\n"
        "  enabled: true\n"
        "  independent_model: true\n"
        "  can_consolidate_memories: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not consolidate"):
        load_summarizer_settings(config_path)


def test_personality_classifier_requires_validated_activation(tmp_path) -> None:
    config_path = tmp_path / "personality-classifier.yaml"
    config_path.write_text(
        "personality_classifier:\n"
        "  enabled: false\n"
        "  validated: false\n"
        "  can_infer_topics: false\n"
        "  can_infer_style: false\n",
        encoding="utf-8",
    )
    settings = load_personality_classifier_settings(config_path)
    assert settings.enabled is False
    assert settings.validated is False

    config_path.write_text(
        "personality_classifier:\n"
        "  enabled: true\n"
        "  validated: false\n"
        "  can_infer_topics: true\n"
        "  can_infer_style: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires validated=true"):
        load_personality_classifier_settings(config_path)


def test_entity_extractor_requires_validation_and_cannot_write(tmp_path) -> None:
    config_path = tmp_path / "entity-extractor.yaml"
    config_path.write_text(
        "entity_extractor:\n"
        "  enabled: false\n"
        "  validated: false\n"
        "  can_write_entities: false\n",
        encoding="utf-8",
    )
    settings = load_entity_extractor_settings(config_path)
    assert settings.enabled is False
    assert settings.validated is False
    assert settings.can_write_entities is False

    config_path.write_text(
        "entity_extractor:\n"
        "  enabled: true\n"
        "  validated: false\n"
        "  can_write_entities: false\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="validated=true"):
        load_entity_extractor_settings(config_path)

    config_path.write_text(
        "entity_extractor:\n"
        "  enabled: true\n"
        "  validated: true\n"
        "  can_write_entities: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not write"):
        load_entity_extractor_settings(config_path)


def test_evolution_requires_validation_and_cannot_modify_source(tmp_path) -> None:
    config_path = tmp_path / "evolution.yaml"
    config_path.write_text(
        "evolution:\n"
        "  enabled: false\n"
        "  require_baseline_checkpoint: true\n"
        "  require_comparative_validation: true\n"
        "  can_modify_source: false\n",
        encoding="utf-8",
    )
    settings = load_evolution_settings(config_path)
    assert settings.enabled is False
    assert settings.require_baseline_checkpoint is True

    config_path.write_text(
        "evolution:\n"
        "  enabled: true\n"
        "  require_baseline_checkpoint: true\n"
        "  require_comparative_validation: true\n"
        "  can_modify_source: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="modify source"):
        load_evolution_settings(config_path)
