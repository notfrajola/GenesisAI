"""Validated model configuration loaded from the project YAML file."""
from dataclasses import dataclass
from pathlib import Path

import yaml

BYTE_VOCAB_SIZE = 256
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "genesis.yaml"


@dataclass(frozen=True, slots=True)
class GenesisConfig:
    context_bytes: int = 256
    width: int = 320
    heads: int = 5
    layers: int = 4
    ff_multiplier: int = 4

    def __post_init__(self) -> None:
        for key in ("context_bytes", "width", "heads", "layers", "ff_multiplier"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")


@dataclass(frozen=True, slots=True)
class PersonalitySettings:
    enabled: bool
    preference_scale_min: int
    preference_scale_max: int
    high_inertia: bool
    minimum_consistent_signals: int
    minimum_signal_confidence: float
    hysteresis_margin: float


@dataclass(frozen=True, slots=True)
class SummarizerSettings:
    enabled: bool
    independent_model: bool
    can_consolidate_memories: bool


@dataclass(frozen=True, slots=True)
class PersonalityClassifierSettings:
    enabled: bool
    validated: bool
    can_infer_topics: bool
    can_infer_style: bool


@dataclass(frozen=True, slots=True)
class EntityExtractorSettings:
    enabled: bool
    validated: bool
    can_write_entities: bool


@dataclass(frozen=True, slots=True)
class EvolutionSettings:
    enabled: bool
    require_baseline_checkpoint: bool
    require_comparative_validation: bool
    can_modify_source: bool


def load_model_config(path: Path | None = None) -> GenesisConfig:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    model = document.get("model")
    if not isinstance(model, dict):
        raise TypeError(f"Expected a model mapping in {config_path}.")
    if model.get("family") != "byte_level_decoder":
        raise ValueError("Only the byte_level_decoder model family is supported.")
    if type(model.get("vocabulary_size")) is not int or model["vocabulary_size"] != BYTE_VOCAB_SIZE:
        raise ValueError(f"vocabulary_size must be {BYTE_VOCAB_SIZE}.")

    required_fields = ("context_length", "d_model", "n_heads", "layers", "ff_multiplier")
    missing_fields = [field for field in required_fields if field not in model]
    if missing_fields:
        raise ValueError(f"Missing model configuration fields: {', '.join(missing_fields)}.")

    return GenesisConfig(
        context_bytes=model["context_length"],
        width=model["d_model"],
        heads=model["n_heads"],
        layers=model["layers"],
        ff_multiplier=model["ff_multiplier"],
    )


def load_replay_buffer_size(path: Path | None = None) -> int:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    training = document.get("training")
    if not isinstance(training, dict):
        raise TypeError(f"Expected a training mapping in {config_path}.")
    capacity = training.get("replay_buffer_size")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("training.replay_buffer_size must be a positive integer.")
    return capacity


def load_episodic_memory_enabled(path: Path | None = None) -> bool:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    memory = document.get("memory")
    if not isinstance(memory, dict):
        raise TypeError(f"Expected a memory mapping in {config_path}.")
    enabled = memory.get("episodic_enabled")
    if type(enabled) is not bool:
        raise TypeError("memory.episodic_enabled must be a boolean.")
    return enabled


def load_active_episode_limit(path: Path | None = None) -> int:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    memory = document.get("memory")
    if not isinstance(memory, dict):
        raise TypeError(f"Expected a memory mapping in {config_path}.")
    limit = memory.get("active_episode_limit")
    if type(limit) is not int or limit < 1:
        raise ValueError("memory.active_episode_limit must be a positive integer.")
    return limit


def load_moral_enabled(path: Path | None = None) -> bool:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    moral = document.get("moral")
    if not isinstance(moral, dict):
        raise TypeError(f"Expected a moral mapping in {config_path}.")
    enabled = moral.get("enabled")
    independent = moral.get("independent_model")
    can_delete = moral.get("can_delete_memories")
    if type(enabled) is not bool:
        raise TypeError("moral.enabled must be a boolean.")
    if independent is not True:
        raise ValueError("The Moral model must remain independent.")
    if can_delete is not False:
        raise ValueError("The Moral model must not be allowed to delete memories.")
    return enabled


def load_personality_settings(path: Path | None = None) -> PersonalitySettings:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    personality = document.get("personality")
    if not isinstance(personality, dict):
        raise TypeError(f"Expected a personality mapping in {config_path}.")
    enabled = personality.get("enabled")
    scale_min = personality.get("preference_scale_min")
    scale_max = personality.get("preference_scale_max")
    high_inertia = personality.get("high_inertia")
    consistent_signals = personality.get("minimum_consistent_signals")
    signal_confidence = personality.get("minimum_signal_confidence")
    hysteresis_margin = personality.get("hysteresis_margin")
    if type(enabled) is not bool:
        raise TypeError("personality.enabled must be a boolean.")
    if type(high_inertia) is not bool:
        raise TypeError("personality.high_inertia must be a boolean.")
    if (
        type(scale_min) is not int
        or type(scale_max) is not int
        or scale_min != 1
        or scale_max != 4
    ):
        raise ValueError("personality preference scale must remain 1 through 4.")
    if type(consistent_signals) is not int or consistent_signals < 1:
        raise ValueError(
            "personality.minimum_consistent_signals must be a positive integer."
        )
    if (
        not isinstance(signal_confidence, (int, float))
        or isinstance(signal_confidence, bool)
        or not 0 < signal_confidence <= 1
    ):
        raise ValueError(
            "personality.minimum_signal_confidence must be greater than 0 and at most 1."
        )
    if (
        not isinstance(hysteresis_margin, (int, float))
        or isinstance(hysteresis_margin, bool)
        or not 0 < hysteresis_margin <= 1
    ):
        raise ValueError(
            "personality.hysteresis_margin must be greater than 0 and at most 1."
        )
    return PersonalitySettings(
        enabled,
        scale_min,
        scale_max,
        high_inertia,
        consistent_signals,
        float(signal_confidence),
        float(hysteresis_margin),
    )


def load_summarizer_settings(path: Path | None = None) -> SummarizerSettings:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    summarizer = document.get("summarizer")
    if not isinstance(summarizer, dict):
        raise TypeError(f"Expected a summarizer mapping in {config_path}.")
    enabled = summarizer.get("enabled")
    independent = summarizer.get("independent_model")
    can_consolidate = summarizer.get("can_consolidate_memories")
    if type(enabled) is not bool:
        raise TypeError("summarizer.enabled must be a boolean.")
    if independent is not True:
        raise ValueError("The summarizer model must remain independent.")
    if can_consolidate is not False:
        raise ValueError("The summarizer must not consolidate memories automatically.")
    return SummarizerSettings(enabled, independent, can_consolidate)


def load_personality_classifier_settings(
    path: Path | None = None,
) -> PersonalityClassifierSettings:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    classifier = document.get("personality_classifier")
    if not isinstance(classifier, dict):
        raise TypeError(
            f"Expected a personality_classifier mapping in {config_path}."
        )
    enabled = classifier.get("enabled")
    validated = classifier.get("validated")
    can_infer_topics = classifier.get("can_infer_topics")
    can_infer_style = classifier.get("can_infer_style")
    if type(enabled) is not bool:
        raise TypeError("personality_classifier.enabled must be a boolean.")
    if type(validated) is not bool:
        raise TypeError("personality_classifier.validated must be a boolean.")
    if type(can_infer_topics) is not bool or type(can_infer_style) is not bool:
        raise TypeError(
            "Personality classifier inference flags must be booleans."
        )
    if enabled and not validated:
        raise ValueError(
            "Personality classifier inference requires validated=true."
        )
    if enabled and (not can_infer_topics or not can_infer_style):
        raise ValueError(
            "Validated personality inference must allow style and topic inference."
        )
    return PersonalityClassifierSettings(
        enabled,
        validated,
        can_infer_topics,
        can_infer_style,
    )


def load_entity_extractor_settings(
    path: Path | None = None,
) -> EntityExtractorSettings:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    extractor = document.get("entity_extractor")
    if not isinstance(extractor, dict):
        raise TypeError(
            f"Expected an entity_extractor mapping in {config_path}."
        )
    enabled = extractor.get("enabled")
    validated = extractor.get("validated")
    can_write_entities = extractor.get("can_write_entities")
    if type(enabled) is not bool:
        raise TypeError("entity_extractor.enabled must be a boolean.")
    if type(validated) is not bool:
        raise TypeError("entity_extractor.validated must be a boolean.")
    if type(can_write_entities) is not bool:
        raise TypeError(
            "entity_extractor.can_write_entities must be a boolean."
        )
    if enabled and not validated:
        raise ValueError(
            "Entity extractor activation requires validated=true."
        )
    if can_write_entities:
        raise ValueError(
            "Entity extraction must not write entities automatically."
        )
    return EntityExtractorSettings(
        enabled,
        validated,
        can_write_entities,
    )


def load_evolution_settings(
    path: Path | None = None,
) -> EvolutionSettings:
    config_path = path or DEFAULT_CONFIG_PATH
    document = _read_configuration(config_path)
    evolution = document.get("evolution")
    if not isinstance(evolution, dict):
        raise TypeError(
            f"Expected an evolution mapping in {config_path}."
        )
    enabled = evolution.get("enabled")
    require_baseline = evolution.get("require_baseline_checkpoint")
    require_validation = evolution.get("require_comparative_validation")
    can_modify_source = evolution.get("can_modify_source")
    if type(enabled) is not bool:
        raise TypeError("evolution.enabled must be a boolean.")
    if type(require_baseline) is not bool:
        raise TypeError("evolution.require_baseline_checkpoint must be a boolean.")
    if type(require_validation) is not bool:
        raise TypeError(
            "evolution.require_comparative_validation must be a boolean."
        )
    if type(can_modify_source) is not bool:
        raise TypeError("evolution.can_modify_source must be a boolean.")
    if can_modify_source:
        raise ValueError("Evolution must not modify source code.")
    if enabled and (not require_baseline or not require_validation):
        raise ValueError(
            "Evolution requires a baseline checkpoint and comparative validation."
        )
    return EvolutionSettings(
        enabled,
        require_baseline,
        require_validation,
        can_modify_source,
    )


def _read_configuration(path: Path) -> dict[str, object]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"Expected a YAML mapping in {path}.")
    return document
