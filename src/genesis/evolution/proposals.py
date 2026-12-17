"""Safe expansion and pruning proposals for the Genesis configuration."""
import math
from dataclasses import dataclass

from genesis.core.configuration import GenesisConfig

EVOLUTION_FORMAT_VERSION = 1
EVOLUTION_PROPOSAL_VERSION = "structural-v1"
MIN_PARAMETER_INCREASE = 1.05
MAX_PARAMETER_RATIO = 2.0


@dataclass(frozen=True, slots=True)
class StructuralProposal:
    version: str
    operation: str
    target: str
    baseline_parameters: int
    variant_parameters: int
    hypothesis: str
    justification: str
    baseline_config: GenesisConfig
    variant_config: GenesisConfig


def _same_except(
    config: GenesisConfig,
    *,
    width: int | None = None,
    layers: int | None = None,
) -> GenesisConfig:
    return GenesisConfig(
        context_bytes=config.context_bytes,
        width=config.width if width is None else width,
        heads=config.heads,
        layers=config.layers if layers is None else layers,
        ff_multiplier=config.ff_multiplier,
    )


def estimate_parameter_count(config: GenesisConfig) -> int:
    byte_embedding = 256 * config.width
    position_embedding = config.context_bytes * config.width
    hidden = config.width * config.ff_multiplier
    block_params = (
        4 * config.width * config.width
        + 2 * config.width * hidden
        + (3 * config.width)
        + config.width
        + hidden
        + config.width
        + 4 * config.width
    )
    return (
        byte_embedding
        + position_embedding
        + block_params * config.layers
        + 2 * config.width
        + 256 * config.width
    )


def create_structural_proposal(
    baseline: GenesisConfig,
    *,
    operation: str,
    target: str,
    hypothesis: str,
    justification: str,
) -> StructuralProposal:
    if operation not in {"expand", "prune"}:
        raise ValueError("operation must be expand or prune.")
    if target not in {"width", "layers"}:
        raise ValueError("target must be width or layers.")
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ValueError("hypothesis must be nonempty text.")
    if not isinstance(justification, str) or not justification.strip():
        raise ValueError("justification must be nonempty text.")

    if target == "width":
        if operation == "expand":
            variant_width = math.ceil(baseline.width * 1.25)
        else:
            variant_width = math.floor(baseline.width * 0.75)
        if variant_width % baseline.heads:
            variant_width += baseline.heads - (variant_width % baseline.heads)
        if variant_width < baseline.heads:
            raise ValueError("Pruned width cannot be smaller than the attention head count.")
        variant = _same_except(baseline, width=variant_width)
    else:
        variant_layers = (
            baseline.layers + 1
            if operation == "expand"
            else max(1, baseline.layers - 1)
        )
        variant = _same_except(baseline, layers=variant_layers)

    baseline_parameters = estimate_parameter_count(baseline)
    variant_parameters = estimate_parameter_count(variant)
    ratio = variant_parameters / baseline_parameters
    if (
        operation == "expand"
        and (ratio < MIN_PARAMETER_INCREASE or ratio > MAX_PARAMETER_RATIO)
    ):
        raise ValueError("Expansion proposal is outside the safe parameter ratio.")
    if operation == "prune" and not 0.5 <= ratio < 1:
        raise ValueError("Pruning proposal is outside the safe parameter ratio.")
    if variant_parameters == baseline_parameters:
        raise ValueError("Proposal must change the parameter count.")
    return StructuralProposal(
        EVOLUTION_PROPOSAL_VERSION,
        operation,
        target,
        baseline_parameters,
        variant_parameters,
        hypothesis.strip(),
        justification.strip(),
        baseline,
        variant,
    )
