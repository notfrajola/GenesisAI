import pytest

from genesis.evolution.comparison import compare_structural_runs


def test_structural_comparison_accepts_only_loss_improvement_and_no_accuracy_regression() -> None:
    accepted = compare_structural_runs(
        baseline_loss=1.0,
        variant_loss=0.8,
        baseline_accuracy=0.75,
        variant_accuracy=0.76,
    )
    assert accepted.passed is True
    assert accepted.loss_reduction == pytest.approx(0.2)
    assert accepted.accuracy_delta == pytest.approx(0.01)

    loss_regression = compare_structural_runs(
        baseline_loss=1.0,
        variant_loss=1.1,
        baseline_accuracy=0.75,
        variant_accuracy=0.75,
    )
    assert loss_regression.passed is False

    accuracy_regression = compare_structural_runs(
        baseline_loss=1.0,
        variant_loss=0.9,
        baseline_accuracy=0.75,
        variant_accuracy=0.74,
    )
    assert accuracy_regression.passed is False


@pytest.mark.parametrize(
    ("baseline_loss", "variant_loss", "baseline_accuracy", "variant_accuracy"),
    [
        (-1.0, 0.5, 0.5, 0.6),
        (1.0, float("inf"), 0.5, 0.6),
        (1.0, 0.5, -0.1, 0.6),
        (1.0, 0.5, 0.5, 1.1),
    ],
)
def test_structural_comparison_rejects_invalid_metrics(
    baseline_loss: float,
    variant_loss: float,
    baseline_accuracy: float,
    variant_accuracy: float,
) -> None:
    with pytest.raises(ValueError, match="metric|accuracy|loss"):
        compare_structural_runs(
            baseline_loss=baseline_loss,
            variant_loss=variant_loss,
            baseline_accuracy=baseline_accuracy,
            variant_accuracy=variant_accuracy,
        )
