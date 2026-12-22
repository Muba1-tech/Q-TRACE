"""Mathematical failure and distribution divergence metrics for Q-TRACE."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set


def normalize_counts(counts: Dict[str, int | float]) -> Dict[str, float]:
    """Convert raw shot counts or unnormalized weights into a probability distribution."""
    total = float(sum(max(0.0, float(v)) for v in counts.values()))
    if total <= 0.0:
        return {}
    return {k: max(0.0, float(v)) / total for k, v in counts.items()}


def _aligned_vectors(
    p: Dict[str, float], q: Dict[str, float]
) -> tuple[List[str], List[float], List[float]]:
    keys = sorted(set(p.keys()) | set(q.keys()))
    p_vec = [max(0.0, float(p.get(k, 0.0))) for k in keys]
    q_vec = [max(0.0, float(q.get(k, 0.0))) for k in keys]
    p_sum = sum(p_vec)
    q_sum = sum(q_vec)
    if p_sum > 0:
        p_vec = [x / p_sum for x in p_vec]
    if q_sum > 0:
        q_vec = [x / q_sum for x in q_vec]
    return keys, p_vec, q_vec


def total_variation_distance(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Compute TV(P, Q) = 0.5 * sum_x |P(x) - Q(x)| in [0, 1].

    Limitation: Sensitive only to computational-basis outcome probabilities; phase
    errors prior to Z-basis measurement that leave computational populations unchanged
    are invisible to TV distance unless measured in rotated bases.
    """
    _, pv, qv = _aligned_vectors(p, q)
    if not pv:
        return 0.0
    return float(0.5 * sum(abs(a - b) for a, b in zip(pv, qv)))


def hellinger_distance(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Compute H(P, Q) = (1 / sqrt(2)) * sqrt(sum_x (sqrt(P(x)) - sqrt(Q(x)))^2) in [0, 1].

    Limitation: Like TV distance, operates on classical readout probabilities rather than
    full density-matrix coherences; finite-shot zero counts can slightly inflate H(P, Q).
    """
    _, pv, qv = _aligned_vectors(p, q)
    if not pv:
        return 0.0
    sq_diff = sum((math.sqrt(a) - math.sqrt(b)) ** 2 for a, b in zip(pv, qv))
    return float(min(1.0, math.sqrt(max(0.0, sq_diff)) / math.sqrt(2.0)))


def classical_fidelity(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Compute classical Bhattacharyya fidelity F_cl(P, Q) = (sum_x sqrt(P(x) * Q(x)))^2 in [0, 1].

    Note: Classical fidelity equals 1 - H(P, Q)^2 (up to floating-point precision) and
    upper-bounds quantum state fidelity; it cannot detect relative-phase decoherence alone.
    """
    _, pv, qv = _aligned_vectors(p, q)
    if not pv:
        return 0.0
    bc = sum(math.sqrt(a * b) for a, b in zip(pv, qv))
    return float(min(1.0, max(0.0, bc * bc)))


def max_probability_deviation(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Compute L_inf deviation max_x |P(x) - Q(x)|."""
    _, pv, qv = _aligned_vectors(p, q)
    if not pv:
        return 0.0
    return float(max(abs(a - b) for a, b in zip(pv, qv)))


def l2_distribution_deviation(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Compute Euclidean (L2) deviation sqrt(sum_x (P(x) - Q(x))^2)."""
    _, pv, qv = _aligned_vectors(p, q)
    if not pv:
        return 0.0
    return float(math.sqrt(sum((a - b) ** 2 for a, b in zip(pv, qv))))


def compute_success_probability(
    probs: Dict[str, float],
    expected_outcomes: Optional[Set[str]] = None,
    success_predicate: Optional[Callable[[str], bool]] = None,
    ideal_probs: Optional[Dict[str, float]] = None,
) -> float:
    """Compute algorithm success probability on valid computational-basis outcomes.

    Resolution order:
    1. If `success_predicate` is given, sum P(x) over bitstrings x satisfying predicate(x).
    2. Else if `expected_outcomes` is non-empty, sum P(x) over x in expected_outcomes.
    3. Else if `ideal_probs` is given, sum P(x) over the dominant ideal support
       (bitstrings whose ideal probability exceeds 1 / (2 * len(ideal_probs))).
    """
    norm_p = normalize_counts(probs)
    if not norm_p:
        return 0.0
    if success_predicate is not None:
        return float(sum(v for k, v in norm_p.items() if success_predicate(k)))
    if expected_outcomes:
        return float(sum(v for k, v in norm_p.items() if k in expected_outcomes))
    if ideal_probs:
        norm_i = normalize_counts(ideal_probs)
        threshold = max(1e-6, 0.5 / max(1, len(norm_i)))
        support = {k for k, v in norm_i.items() if v >= threshold}
        if support:
            return float(sum(v for k, v in norm_p.items() if k in support))
    return float(max(norm_p.values()))


def classify_failure_severity(tv_distance: float, success_drop: float) -> str:
    """Categorize degradation severity deterministically from TV distance and success loss."""
    score = max(tv_distance, max(0.0, success_drop))
    if score < 0.03:
        return "NONE"
    if score < 0.10:
        return "LOW"
    if score < 0.25:
        return "MODERATE"
    if score < 0.45:
        return "HIGH"
    return "CRITICAL"


@dataclass
class DistributionMetrics:
    tv_distance: float
    hellinger_distance: float
    classical_fidelity: float
    max_deviation: float
    l2_deviation: float
    success_probability_ideal: float
    success_probability_noisy: float
    success_drop: float
    out_of_support_error_rate: float
    failure_severity: str

    def to_dict(self) -> Dict[str, float | str]:
        return {
            "tv_distance": self.tv_distance,
            "hellinger_distance": self.hellinger_distance,
            "classical_fidelity": self.classical_fidelity,
            "max_deviation": self.max_deviation,
            "l2_deviation": self.l2_deviation,
            "success_probability_ideal": self.success_probability_ideal,
            "success_probability_noisy": self.success_probability_noisy,
            "success_drop": self.success_drop,
            "out_of_support_error_rate": self.out_of_support_error_rate,
            "failure_severity": self.failure_severity,
        }


def evaluate_distribution_metrics(
    ideal_counts: Dict[str, int | float],
    noisy_counts: Dict[str, int | float],
    expected_outcomes: Optional[Set[str]] = None,
    success_predicate: Optional[Callable[[str], bool]] = None,
) -> DistributionMetrics:
    """Compute the full suite of mathematically verified failure metrics."""
    p_ideal = normalize_counts(ideal_counts)
    p_noisy = normalize_counts(noisy_counts)

    tv = total_variation_distance(p_ideal, p_noisy)
    hell = hellinger_distance(p_ideal, p_noisy)
    fid = classical_fidelity(p_ideal, p_noisy)
    max_dev = max_probability_deviation(p_ideal, p_noisy)
    l2_dev = l2_distribution_deviation(p_ideal, p_noisy)

    succ_ideal = compute_success_probability(
        p_ideal, expected_outcomes, success_predicate, ideal_probs=p_ideal
    )
    succ_noisy = compute_success_probability(
        p_noisy, expected_outcomes, success_predicate, ideal_probs=p_ideal
    )
    succ_drop = succ_ideal - succ_noisy

    # Out-of-support error rate: fraction of noisy shots landing outside ideal support
    ideal_support = {k for k, v in p_ideal.items() if v > 1e-9}
    if expected_outcomes:
        ideal_support = expected_outcomes
    if success_predicate is not None:
        out_of_support = float(sum(v for k, v in p_noisy.items() if not success_predicate(k)))
    elif ideal_support:
        out_of_support = float(sum(v for k, v in p_noisy.items() if k not in ideal_support))
    else:
        out_of_support = 0.0

    severity = classify_failure_severity(tv, succ_drop)
    return DistributionMetrics(
        tv_distance=tv,
        hellinger_distance=hell,
        classical_fidelity=fid,
        max_deviation=max_dev,
        l2_deviation=l2_dev,
        success_probability_ideal=succ_ideal,
        success_probability_noisy=succ_noisy,
        success_drop=succ_drop,
        out_of_support_error_rate=out_of_support,
        failure_severity=severity,
    )
