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


def load_model_config(path: Path | None = None) -> GenesisConfig:
    config_path = path or DEFAULT_CONFIG_PATH
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"Expected a YAML mapping in {config_path}.")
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
