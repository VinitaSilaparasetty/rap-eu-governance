"""Governance metrics checked against values worked out by hand."""

import numpy as np
import pytest

from src.metrics import (
    RECALIBRATION_MARGIN,
    compute_drift,
    compute_esys,
    compute_oversight_burden,
    compute_performance,
    recalibrated_threshold,
)


def test_drift_is_zero_for_identical_activations() -> None:
    hidden = np.array([[3.0, 4.0], [1.0, 2.0]])
    assert compute_drift(hidden, hidden.copy()) == pytest.approx(0.0)


def test_drift_is_change_over_baseline_size() -> None:
    # Baseline norm is 5 (a 3-4-5 triangle); the change is 5 in one cell, so drift is 5 / 5.
    baseline = np.array([[3.0, 4.0]])
    fused = np.array([[3.0, 9.0]])
    assert compute_drift(baseline, fused) == pytest.approx(1.0)


def test_performance_gives_accuracy_and_macro_f1() -> None:
    logits = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    labels = np.array([0, 1, 1])
    # Predictions 0, 1, 0: 2 of 3 right. Class 0: precision 1/2, recall 1, F1 2/3.
    # Class 1: precision 1, recall 1/2, F1 2/3. Macro F1 is 2/3.
    scores = compute_performance(logits, labels)
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert scores["f1_macro"] == pytest.approx(2 / 3)


def test_oversight_burden_counts_predictions_below_the_threshold() -> None:
    # Row 1 is a coin flip (top confidence 0.5); row 2 is near certain.
    logits = np.array([[0.0, 0.0], [10.0, 0.0]])
    burden = compute_oversight_burden(logits, confidence_threshold=0.70)
    assert burden["oversight_burden"] == pytest.approx(0.5)
    # Entropy: ln 2 for the coin flip, almost 0 for the other; mean about ln 2 / 2.
    assert burden["mean_entropy"] == pytest.approx(np.log(2) / 2, abs=1e-3)
    assert burden["mean_confidence"] == pytest.approx((0.5 + 1 / (1 + np.exp(-10))) / 2)


def test_prediction_exactly_at_the_threshold_needs_no_review() -> None:
    logits = np.array([[0.0, 0.0]])
    assert compute_oversight_burden(logits, confidence_threshold=0.5)["oversight_burden"] == 0.0


def test_recalibrated_threshold_sits_the_margin_below_mean_top_confidence() -> None:
    threshold, mean_top = recalibrated_threshold(np.array([[0.0, 0.0], [0.0, 0.0]]))
    assert RECALIBRATION_MARGIN == 0.03
    assert mean_top == pytest.approx(0.5)
    assert threshold == pytest.approx(0.47)


@pytest.mark.parametrize(
    ("accuracy", "burden", "expected"),
    [
        (0.8, 0.5, 0.2),  # gain 0.3 over chance, divided by 1.5
        (0.8, 0.0, 0.3),  # no review needed: the whole gain counts
        (0.4, 0.2, 0.0),  # below chance: no gain, never negative
    ],
)
def test_esys_is_gain_over_chance_per_unit_oversight(
    accuracy: float, burden: float, expected: float
) -> None:
    assert compute_esys(accuracy, burden) == pytest.approx(expected)
