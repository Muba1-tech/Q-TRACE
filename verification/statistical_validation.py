"""Multi-seed paired statistical validation and held-out unseen noise generalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import cirq
import numpy as np
from scipy import stats

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import CircuitSpec
from core.metrics import evaluate_distribution_metrics
from core.quantum_simulator import QuantumSimulator


@dataclass
class StatisticalValidationResult:
    num_seeds: int
    tv_baseline_mean: float
    tv_candidate_mean: float
    tv_delta_mean: float  # candidate - baseline (negative = improvement)
    tv_ci_low: float
    tv_ci_high: float
    p_value_ttest: float
    p_value_wilcoxon: float
    success_baseline_mean: float
    success_candidate_mean: float
    success_delta_mean: float
    heldout_noise_label: str
    heldout_tv_baseline_mean: float
    heldout_tv_candidate_mean: float
    heldout_tv_delta_mean: float
    heldout_p_value: float
    seeds: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_seeds": self.num_seeds,
            "tv_baseline_mean": self.tv_baseline_mean,
            "tv_candidate_mean": self.tv_candidate_mean,
            "tv_delta_mean": self.tv_delta_mean,
            "tv_ci_low": self.tv_ci_low,
            "tv_ci_high": self.tv_ci_high,
            "p_value_ttest": self.p_value_ttest,
            "p_value_wilcoxon": self.p_value_wilcoxon,
            "success_baseline_mean": self.success_baseline_mean,
            "success_candidate_mean": self.success_candidate_mean,
            "success_delta_mean": self.success_delta_mean,
            "heldout_noise_label": self.heldout_noise_label,
            "heldout_tv_baseline_mean": self.heldout_tv_baseline_mean,
            "heldout_tv_candidate_mean": self.heldout_tv_candidate_mean,
            "heldout_tv_delta_mean": self.heldout_tv_delta_mean,
            "heldout_p_value": self.heldout_p_value,
            "seeds": self.seeds,
        }


def build_heldout_noise_config(primary_noise: NoiseConfig) -> NoiseConfig:
    """Construct an unseen held-out noise channel & shifted strength for generalization testing."""
    base_s = max(0.02, min(0.15, primary_noise.effective_intensity() * 0.45))
    if primary_noise.noise_type == NoiseType.COMPOSITE:
        # Held-out: stronger amplitude+phase damping + readout mismatch
        return NoiseConfig(
            noise_type=NoiseType.AMPLITUDE_DAMPING,
            amplitude_damping_gamma=min(0.25, base_s * 1.15),
            phase_damping_gamma=min(0.25, base_s * 0.90),
            measurement_error_prob=min(0.20, primary_noise.measurement_error_prob * 0.8 + 0.015),
            label="heldout_damping_plus_readout",
        )
    # Held-out: composite unseen channel mixing damping + depolarizing + readout
    return NoiseConfig(
        noise_type=NoiseType.COMPOSITE,
        single_qubit_depolarizing=min(0.15, base_s * 0.6),
        two_qubit_depolarizing=min(0.25, base_s * 1.2),
        amplitude_damping_gamma=min(0.15, base_s * 0.6),
        phase_damping_gamma=min(0.15, base_s * 0.6),
        measurement_error_prob=min(0.15, base_s * 0.5),
        label="heldout_composite_unseen",
    )


def _paired_summary(b: List[float], c: List[float]) -> tuple[float, float, float, float, float]:
    b_arr = np.asarray(b, dtype=float)
    c_arr = np.asarray(c, dtype=float)
    diff = c_arr - b_arr
    n = len(diff)
    mean_diff = float(np.mean(diff))
    if n < 2:
        return mean_diff, mean_diff, mean_diff, 1.0, 1.0
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n)
    if se < 1e-12:
        p_t = 0.0 if abs(mean_diff) > 1e-9 else 1.0
        return mean_diff, mean_diff, mean_diff, p_t, p_t
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = mean_diff - t_crit * se
    ci_hi = mean_diff + t_crit * se
    _, p_t = stats.ttest_rel(c_arr, b_arr)
    p_t_f = 1.0 if np.isnan(p_t) else float(p_t)
    try:
        if np.allclose(diff, 0.0):
            p_w_f = 1.0
        else:
            _, p_w = stats.wilcoxon(diff)
            p_w_f = 1.0 if np.isnan(p_w) else float(p_w)
    except Exception:
        p_w_f = p_t_f
    return mean_diff, float(ci_lo), float(ci_hi), p_t_f, p_w_f


class StatisticalValidator:
    """Executes paired-seed replication and unseen-noise generalization checks."""

    def __init__(self, simulator: Optional[QuantumSimulator] = None) -> None:
        self.simulator = simulator or QuantumSimulator()

    def validate(
        self,
        baseline_spec: CircuitSpec,
        candidate_spec: CircuitSpec,
        primary_noise: NoiseConfig,
        postprocess_fn: Optional[
            Callable[[cirq.Circuit, Dict[str, int], NoiseConfig, int], Dict[str, float]]
        ] = None,
        shots: int = 2048,
        base_seed: int = 1000,  # Independent verification seed block
        num_seeds: int = 5,
    ) -> StatisticalValidationResult:
        seeds = [base_seed + i * 7 for i in range(max(3, num_seeds))]
        heldout_noise = build_heldout_noise_config(primary_noise)

        b_tv, c_tv, b_succ, c_succ = [], [], [], []
        hb_tv, hc_tv = [], []

        for s in seeds:
            # Primary noise condition
            ideal_b = self.simulator.run_ideal(baseline_spec.circuit, shots=shots, seed=s)
            noisy_b = self.simulator.run_noisy(baseline_spec.circuit, primary_noise, shots=shots, seed=s)
            ideal_c = self.simulator.run_ideal(candidate_spec.circuit, shots=shots, seed=s)
            noisy_c = self.simulator.run_noisy(candidate_spec.circuit, primary_noise, shots=shots, seed=s)

            cand_dist: Dict[str, int | float] = noisy_c.counts
            if postprocess_fn is not None:
                cand_dist = postprocess_fn(candidate_spec.circuit, noisy_c.counts, primary_noise, s)

            mb = evaluate_distribution_metrics(
                ideal_b.counts, noisy_b.counts, baseline_spec.expected_outcomes or None, baseline_spec.get_success_predicate()
            )
            mc = evaluate_distribution_metrics(
                ideal_c.counts, cand_dist, candidate_spec.expected_outcomes or None, candidate_spec.get_success_predicate()
            )
            b_tv.append(mb.tv_distance)
            c_tv.append(mc.tv_distance)
            b_succ.append(mb.success_probability_noisy)
            c_succ.append(mc.success_probability_noisy)

            # Held-out unseen noise condition
            h_noisy_b = self.simulator.run_noisy(baseline_spec.circuit, heldout_noise, shots=shots, seed=s + 500)
            h_noisy_c = self.simulator.run_noisy(candidate_spec.circuit, heldout_noise, shots=shots, seed=s + 500)
            h_cand_dist: Dict[str, int | float] = h_noisy_c.counts
            if postprocess_fn is not None:
                h_cand_dist = postprocess_fn(candidate_spec.circuit, h_noisy_c.counts, heldout_noise, s + 500)

            hmb = evaluate_distribution_metrics(
                ideal_b.counts, h_noisy_b.counts, baseline_spec.expected_outcomes or None, baseline_spec.get_success_predicate()
            )
            hmc = evaluate_distribution_metrics(
                ideal_c.counts, h_cand_dist, candidate_spec.expected_outcomes or None, candidate_spec.get_success_predicate()
            )
            hb_tv.append(hmb.tv_distance)
            hc_tv.append(hmc.tv_distance)

        tv_delta, ci_lo, ci_hi, p_t, p_w = _paired_summary(b_tv, c_tv)
        h_delta, _, _, hp_t, _ = _paired_summary(hb_tv, hc_tv)

        return StatisticalValidationResult(
            num_seeds=len(seeds),
            tv_baseline_mean=float(np.mean(b_tv)),
            tv_candidate_mean=float(np.mean(c_tv)),
            tv_delta_mean=tv_delta,
            tv_ci_low=ci_lo,
            tv_ci_high=ci_hi,
            p_value_ttest=p_t,
            p_value_wilcoxon=p_w,
            success_baseline_mean=float(np.mean(b_succ)),
            success_candidate_mean=float(np.mean(c_succ)),
            success_delta_mean=float(np.mean(c_succ) - np.mean(b_succ)),
            heldout_noise_label=heldout_noise.label,
            heldout_tv_baseline_mean=float(np.mean(hb_tv)),
            heldout_tv_candidate_mean=float(np.mean(hc_tv)),
            heldout_tv_delta_mean=h_delta,
            heldout_p_value=hp_t,
            seeds=seeds,
        )
