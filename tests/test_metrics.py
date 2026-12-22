"""Unit tests for distribution metrics and mathematical invariants."""

import math
import pytest

from core.metrics import (
    classical_fidelity,
    classify_failure_severity,
    evaluate_distribution_metrics,
    hellinger_distance,
    total_variation_distance,
)


def test_metric_axioms_and_bounds():
    p = {"00": 0.5, "11": 0.5}
    q = {"00": 0.5, "11": 0.5}
    assert total_variation_distance(p, q) == pytest.approx(0.0)
    assert hellinger_distance(p, q) == pytest.approx(0.0)
    assert classical_fidelity(p, q) == pytest.approx(1.0)

    r = {"01": 0.5, "10": 0.5}
    assert total_variation_distance(p, r) == pytest.approx(1.0)
    assert hellinger_distance(p, r) == pytest.approx(1.0)
    assert classical_fidelity(p, r) == pytest.approx(0.0)

    # Known intermediate case: P=(1,0), Q=(0.5, 0.5)
    p1 = {"0": 1.0, "1": 0.0}
    q1 = {"0": 0.5, "1": 0.5}
    assert total_variation_distance(p1, q1) == pytest.approx(0.5)
    expected_hell = math.sqrt((1.0 - math.sqrt(0.5)) ** 2 + 0.5) / math.sqrt(2.0)
    assert hellinger_distance(p1, q1) == pytest.approx(expected_hell)
    assert classical_fidelity(p1, q1) == pytest.approx(0.5)
    # Exact identity: F_cl(P, Q) == (1 - H(P, Q)^2)^2? Wait: H^2 = 1 - BC, so BC^2 = (1 - H^2)^2
    assert classical_fidelity(p1, q1) == pytest.approx((1.0 - hellinger_distance(p1, q1) ** 2) ** 2)


def test_evaluate_distribution_metrics_and_severity():
    ideal = {"00": 500, "11": 500}
    noisy = {"00": 350, "11": 350, "01": 150, "10": 150}
    m = evaluate_distribution_metrics(ideal, noisy, expected_outcomes={"00", "11"})
    assert m.tv_distance == pytest.approx(0.30)
    assert m.success_probability_ideal == pytest.approx(1.0)
    assert m.success_probability_noisy == pytest.approx(0.70)
    assert m.out_of_support_error_rate == pytest.approx(0.30)
    assert m.failure_severity == "HIGH"
    assert classify_failure_severity(0.01, 0.0) == "NONE"
    assert classify_failure_severity(0.50, 0.50) == "CRITICAL"
