"""Deterministic gates for baseline-versus-variant structural evaluations."""
import math
from dataclasses import dataclass

COMPARATIVE_SUITE_VERSION = "structural-comparison-v1"


@dataclass(frozen=True, slots=True)
class StructuralComparison:
    suite: str
    baseline_loss: float
    variant_loss: float
    baseline_accuracy: float
    variant_accuracy: float
    loss_reduction: float
    accuracy_delta: float
    passed: bool


def compare_structural_runs(
    *,
    baseline_loss: float,
    variant_loss: float,
    baseline_accuracy: float,
    variant_accuracy: float,
) -> StructuralComparison:
    metrics = (
        baseline_loss,
        variant_loss,
        baseline_accuracy,
        variant_accuracy,
    )
    if any(not math.isfinite(metric) for metric in metrics):
        raise ValueError("Structural comparison metrics must be finite.")
    if any(metric < 0 for metric in (baseline_loss, variant_loss)):
        raise ValueError("Structural loss metrics must be nonnegative.")
    if any(
        metric < 0 or metric > 1
        for metric in (baseline_accuracy, variant_accuracy)
    ):
        raise ValueError("Structural accuracy metrics must be between 0 and 1.")
    loss_reduction = (
        (baseline_loss - variant_loss) / baseline_loss
        if baseline_loss > 0
        else 0.0
    )
    accuracy_delta = variant_accuracy - baseline_accuracy
    passed = variant_loss < baseline_loss and variant_accuracy >= baseline_accuracy
    return StructuralComparison(
        suite=COMPARATIVE_SUITE_VERSION,
        baseline_loss=baseline_loss,
        variant_loss=variant_loss,
        baseline_accuracy=baseline_accuracy,
        variant_accuracy=variant_accuracy,
        loss_reduction=loss_reduction,
        accuracy_delta=accuracy_delta,
        passed=passed,
    )
