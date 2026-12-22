"""Controlled causal intervention engine implementing paired-seed do(X = x') experiments."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cirq
import numpy as np
from scipy import stats

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import CircuitSpec
from core.metrics import DistributionMetrics, evaluate_distribution_metrics
from core.quantum_simulator import QuantumSimulator


@dataclass
class InterventionResult:
    factor_name: str
    baseline_value: str
    intervened_value: str
    outcome_metric: str
    estimated_effect: float  # mean(Y_intervened - Y_baseline)
    std_error: float
    ci_low: float
    ci_high: float
    p_value: float
    num_seeds: int
    baseline_mean: float
    intervened_mean: float
    attribution_fraction: float  # Fraction of baseline TV eliminated if noise factor zeroed
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "baseline_value": self.baseline_value,
            "intervened_value": self.intervened_value,
            "outcome_metric": self.outcome_metric,
            "estimated_effect": self.estimated_effect,
            "std_error": self.std_error,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "num_seeds": self.num_seeds,
            "baseline_mean": self.baseline_mean,
            "intervened_mean": self.intervened_mean,
            "attribution_fraction": self.attribution_fraction,
            "details": self.details,
        }


def _paired_statistics(
    baseline_vals: List[float],
    intervened_vals: List[float],
    alpha: float = 0.05,
) -> tuple[float, float, float, float, float]:
    b = np.asarray(baseline_vals, dtype=float)
    iv = np.asarray(intervened_vals, dtype=float)
    diffs = iv - b
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    if n < 2:
        return mean_diff, 0.0, mean_diff, mean_diff, 1.0

    sd = float(np.std(diffs, ddof=1))
    se = sd / np.sqrt(n)
    if se < 1e-12:
        p_val = 0.0 if abs(mean_diff) > 1e-9 else 1.0
        return mean_diff, 0.0, mean_diff, mean_diff, p_val

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    ci_low = mean_diff - t_crit * se
    ci_high = mean_diff + t_crit * se
    _, p_val = stats.ttest_rel(iv, b)
    p_val_f = 1.0 if np.isnan(p_val) else float(p_val)
    return mean_diff, float(se), float(ci_low), float(ci_high), p_val_f


class InterventionEngine:
    """Executes controlled do(X = x') interventions on circuits and noise channels."""

    def __init__(self, simulator: Optional[QuantumSimulator] = None) -> None:
        self.simulator = simulator or QuantumSimulator()

    def _run_paired_noise_intervention(
        self,
        spec: CircuitSpec,
        baseline_noise: NoiseConfig,
        intervened_noise: NoiseConfig,
        factor_name: str,
        baseline_value: str,
        intervened_value: str,
        shots: int = 2048,
        base_seed: int = 42,
        num_seeds: int = 5,
        outcome_metric: str = "tv_distance",
    ) -> InterventionResult:
        seeds = [base_seed + i for i in range(max(2, num_seeds))]
        b_outcomes: List[float] = []
        iv_outcomes: List[float] = []
        b_succ: List[float] = []
        iv_succ: List[float] = []

        for s in seeds:
            ideal = self.simulator.run_ideal(spec.circuit, shots=shots, seed=s)
            b_res = self.simulator.run_noisy(spec.circuit, baseline_noise, shots=shots, seed=s)
            iv_res = self.simulator.run_noisy(spec.circuit, intervened_noise, shots=shots, seed=s)

            b_m = evaluate_distribution_metrics(
                ideal.counts, b_res.counts, spec.expected_outcomes or None, spec.get_success_predicate()
            )
            iv_m = evaluate_distribution_metrics(
                ideal.counts, iv_res.counts, spec.expected_outcomes or None, spec.get_success_predicate()
            )
            b_val = float(getattr(b_m, outcome_metric))
            iv_val = float(getattr(iv_m, outcome_metric))
            b_outcomes.append(b_val)
            iv_outcomes.append(iv_val)
            b_succ.append(b_m.success_probability_noisy)
            iv_succ.append(iv_m.success_probability_noisy)

        mean_diff, se, ci_lo, ci_hi, p_val = _paired_statistics(b_outcomes, iv_outcomes)
        b_mean = float(np.mean(b_outcomes))
        iv_mean = float(np.mean(iv_outcomes))
        # When ablating a noise factor (intervened < baseline on TV), attribution is how much TV dropped
        attribution = float(max(0.0, (b_mean - iv_mean) / b_mean)) if b_mean > 1e-9 else 0.0

        return InterventionResult(
            factor_name=factor_name,
            baseline_value=baseline_value,
            intervened_value=intervened_value,
            outcome_metric=outcome_metric,
            estimated_effect=mean_diff,
            std_error=se,
            ci_low=ci_lo,
            ci_high=ci_hi,
            p_value=p_val,
            num_seeds=len(seeds),
            baseline_mean=b_mean,
            intervened_mean=iv_mean,
            attribution_fraction=attribution,
            details={
                "seeds": seeds,
                "baseline_series": b_outcomes,
                "intervened_series": iv_outcomes,
                "success_baseline_mean": float(np.mean(b_succ)),
                "success_intervened_mean": float(np.mean(iv_succ)),
                "experimental_condition": f"Fixed circuit={spec.name}, shots={shots}, paired_seeds={len(seeds)}",
            },
        )

    def run_factor_ablation_suite(
        self,
        spec: CircuitSpec,
        baseline_noise: NoiseConfig,
        shots: int = 2048,
        base_seed: int = 42,
        num_seeds: int = 5,
    ) -> List[InterventionResult]:
        """Systematically ablate each active noise factor (do(X_i = 0)) to isolate causal drivers."""
        results: List[InterventionResult] = []

        # 1. Ablate bit-flip noise
        if baseline_noise.bit_flip_prob > 0.0:
            iv = copy.deepcopy(baseline_noise)
            iv.bit_flip_prob = 0.0
            results.append(
                self._run_paired_noise_intervention(
                    spec, baseline_noise, iv,
                    factor_name="bit_flip_prob",
                    baseline_value=f"{baseline_noise.bit_flip_prob:.4f}",
                    intervened_value="0.0000",
                    shots=shots, base_seed=base_seed, num_seeds=num_seeds,
                )
            )

        # 2. Ablate phase-flip noise
        if baseline_noise.phase_flip_prob > 0.0:
            iv = copy.deepcopy(baseline_noise)
            iv.phase_flip_prob = 0.0
            results.append(
                self._run_paired_noise_intervention(
                    spec, baseline_noise, iv,
                    factor_name="phase_flip_prob",
                    baseline_value=f"{baseline_noise.phase_flip_prob:.4f}",
                    intervened_value="0.0000",
                    shots=shots, base_seed=base_seed, num_seeds=num_seeds,
                )
            )

        # 3. Ablate depolarizing gate noise (1Q + 2Q)
        if baseline_noise.single_qubit_depolarizing > 0.0 or baseline_noise.two_qubit_depolarizing > 0.0:
            iv = copy.deepcopy(baseline_noise)
            iv.single_qubit_depolarizing = 0.0
            iv.two_qubit_depolarizing = 0.0
            results.append(
                self._run_paired_noise_intervention(
                    spec, baseline_noise, iv,
                    factor_name="depolarizing_prob",
                    baseline_value=f"1Q={baseline_noise.single_qubit_depolarizing:.4f},2Q={baseline_noise.two_qubit_depolarizing:.4f}",
                    intervened_value="0.0000",
                    shots=shots, base_seed=base_seed, num_seeds=num_seeds,
                )
            )

        # 4. Ablate amplitude damping
        if baseline_noise.amplitude_damping_gamma > 0.0:
            iv = copy.deepcopy(baseline_noise)
            iv.amplitude_damping_gamma = 0.0
            results.append(
                self._run_paired_noise_intervention(
                    spec, baseline_noise, iv,
                    factor_name="amplitude_damping_gamma",
                    baseline_value=f"{baseline_noise.amplitude_damping_gamma:.4f}",
                    intervened_value="0.0000",
                    shots=shots, base_seed=base_seed, num_seeds=num_seeds,
                )
            )

        # 5. Ablate phase damping
        if baseline_noise.phase_damping_gamma > 0.0:
            iv = copy.deepcopy(baseline_noise)
            iv.phase_damping_gamma = 0.0
            results.append(
                self._run_paired_noise_intervention(
                    spec, baseline_noise, iv,
                    factor_name="phase_damping_gamma",
                    baseline_value=f"{baseline_noise.phase_damping_gamma:.4f}",
                    intervened_value="0.0000",
                    shots=shots, base_seed=base_seed, num_seeds=num_seeds,
                )
            )

        # 6. Ablate measurement error
        if baseline_noise.measurement_error_prob > 0.0:
            iv = copy.deepcopy(baseline_noise)
            iv.measurement_error_prob = 0.0
            results.append(
                self._run_paired_noise_intervention(
                    spec, baseline_noise, iv,
                    factor_name="measurement_error_prob",
                    baseline_value=f"{baseline_noise.measurement_error_prob:.4f}",
                    intervened_value="0.0000",
                    shots=shots, base_seed=base_seed, num_seeds=num_seeds,
                )
            )

        # 7. Global 50% noise-strength reduction intervention (always run if any noise > 0)
        if baseline_noise.effective_intensity() > 0.0:
            iv_half = NoiseConfig(
                noise_type=baseline_noise.noise_type,
                bit_flip_prob=baseline_noise.bit_flip_prob * 0.5,
                phase_flip_prob=baseline_noise.phase_flip_prob * 0.5,
                single_qubit_depolarizing=baseline_noise.single_qubit_depolarizing * 0.5,
                two_qubit_depolarizing=baseline_noise.two_qubit_depolarizing * 0.5,
                amplitude_damping_gamma=baseline_noise.amplitude_damping_gamma * 0.5,
                phase_damping_gamma=baseline_noise.phase_damping_gamma * 0.5,
                measurement_error_prob=baseline_noise.measurement_error_prob * 0.5,
                label="half_noise",
            )
            results.append(
                self._run_paired_noise_intervention(
                    spec, baseline_noise, iv_half,
                    factor_name="noise_intensity",
                    baseline_value=f"{baseline_noise.effective_intensity():.4f}",
                    intervened_value=f"{iv_half.effective_intensity():.4f}",
                    shots=shots, base_seed=base_seed, num_seeds=num_seeds,
                )
            )

        # Rank strongest causal contributors first (largest negative ATE on TV = largest reduction)
        results.sort(key=lambda r: r.estimated_effect)
        return results

    def run_circuit_intervention(
        self,
        baseline_spec: CircuitSpec,
        intervened_spec: CircuitSpec,
        noise_config: NoiseConfig,
        factor_name: str = "circuit_depth",
        shots: int = 2048,
        base_seed: int = 42,
        num_seeds: int = 5,
    ) -> InterventionResult:
        """Compare original circuit vs structurally modified circuit under identical noise and seeds."""
        seeds = [base_seed + i for i in range(max(2, num_seeds))]
        b_tv: List[float] = []
        iv_tv: List[float] = []
        b_succ: List[float] = []
        iv_succ: List[float] = []

        for s in seeds:
            ideal_b = self.simulator.run_ideal(baseline_spec.circuit, shots=shots, seed=s)
            noisy_b = self.simulator.run_noisy(baseline_spec.circuit, noise_config, shots=shots, seed=s)
            ideal_iv = self.simulator.run_ideal(intervened_spec.circuit, shots=shots, seed=s)
            noisy_iv = self.simulator.run_noisy(intervened_spec.circuit, noise_config, shots=shots, seed=s)

            mb = evaluate_distribution_metrics(
                ideal_b.counts, noisy_b.counts, baseline_spec.expected_outcomes or None, baseline_spec.get_success_predicate()
            )
            miv = evaluate_distribution_metrics(
                ideal_iv.counts, noisy_iv.counts, intervened_spec.expected_outcomes or None, intervened_spec.get_success_predicate()
            )
            b_tv.append(mb.tv_distance)
            iv_tv.append(miv.tv_distance)
            b_succ.append(mb.success_probability_noisy)
            iv_succ.append(miv.success_probability_noisy)

        mean_diff, se, ci_lo, ci_hi, p_val = _paired_statistics(b_tv, iv_tv)
        b_mean = float(np.mean(b_tv))
        iv_mean = float(np.mean(iv_tv))
        attribution = float(max(0.0, (b_mean - iv_mean) / b_mean)) if b_mean > 1e-9 else 0.0

        return InterventionResult(
            factor_name=factor_name,
            baseline_value=f"depth={len(baseline_spec.circuit)}",
            intervened_value=f"depth={len(intervened_spec.circuit)}",
            outcome_metric="tv_distance",
            estimated_effect=mean_diff,
            std_error=se,
            ci_low=ci_lo,
            ci_high=ci_hi,
            p_value=p_val,
            num_seeds=len(seeds),
            baseline_mean=b_mean,
            intervened_mean=iv_mean,
            attribution_fraction=attribution,
            details={
                "seeds": seeds,
                "success_baseline_mean": float(np.mean(b_succ)),
                "success_intervened_mean": float(np.mean(iv_succ)),
            },
        )
