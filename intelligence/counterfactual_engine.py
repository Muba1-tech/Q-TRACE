"""Counterfactual experiment engine: predicts and executes controlled alternative worlds."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import cirq
import numpy as np

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import CircuitSpec
from core.metrics import DistributionMetrics, evaluate_distribution_metrics, normalize_counts
from core.quantum_simulator import QuantumSimulator
from intelligence.intervention_engine import _paired_statistics


@dataclass
class CounterfactualOutcome:
    question: str
    intervention_type: str
    predicted_tv_change: float
    measured_tv_change: float
    predicted_success_change: float
    measured_success_change: float
    baseline_metrics: DistributionMetrics
    counterfactual_metrics: DistributionMetrics
    baseline_counts: Dict[str, int]
    counterfactual_counts: Dict[str, int]
    ideal_counts: Dict[str, int]
    ci_low: float
    ci_high: float
    p_value: float
    num_seeds: int
    experimental_conditions: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "intervention_type": self.intervention_type,
            "predicted_tv_change": self.predicted_tv_change,
            "measured_tv_change": self.measured_tv_change,
            "predicted_success_change": self.predicted_success_change,
            "measured_success_change": self.measured_success_change,
            "baseline_metrics": self.baseline_metrics.to_dict(),
            "counterfactual_metrics": self.counterfactual_metrics.to_dict(),
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "num_seeds": self.num_seeds,
            "experimental_conditions": self.experimental_conditions,
        }


class CounterfactualEngine:
    """Runs 'What if...?' counterfactual experiments with side-by-side distribution & uncertainty output."""

    def __init__(self, simulator: Optional[QuantumSimulator] = None) -> None:
        self.simulator = simulator or QuantumSimulator()

    def run_noise_reduction_counterfactual(
        self,
        spec: CircuitSpec,
        baseline_noise: NoiseConfig,
        target_parameter: str,
        reduction_fraction: float = 0.5,
        shots: int = 2048,
        seed: int = 42,
        num_seeds: int = 5,
    ) -> CounterfactualOutcome:
        """Answer: 'What would happen if `target_parameter` were reduced by `reduction_fraction`?'"""
        frac = max(0.0, min(1.0, float(reduction_fraction)))
        cf_noise = copy.deepcopy(baseline_noise)

        if target_parameter == "all_noise":
            cf_noise.bit_flip_prob *= 1.0 - frac
            cf_noise.phase_flip_prob *= 1.0 - frac
            cf_noise.single_qubit_depolarizing *= 1.0 - frac
            cf_noise.two_qubit_depolarizing *= 1.0 - frac
            cf_noise.amplitude_damping_gamma *= 1.0 - frac
            cf_noise.phase_damping_gamma *= 1.0 - frac
            cf_noise.measurement_error_prob *= 1.0 - frac
        elif hasattr(cf_noise, target_parameter):
            setattr(cf_noise, target_parameter, float(getattr(cf_noise, target_parameter)) * (1.0 - frac))
        else:
            raise ValueError(f"Unknown noise parameter '{target_parameter}'.")

        question = f"What would happen if {target_parameter} were reduced by {frac * 100:.0f}%?"
        return self._execute_paired_counterfactual(
            question=question,
            intervention_type="noise_parameter_reduction",
            baseline_spec=spec,
            cf_spec=spec,
            baseline_noise=baseline_noise,
            cf_noise=cf_noise,
            shots=shots,
            seed=seed,
            num_seeds=num_seeds,
            extra_conditions={
                "target_parameter": target_parameter,
                "reduction_fraction": frac,
                "baseline_noise": baseline_noise.to_dict(),
                "counterfactual_noise": cf_noise.to_dict(),
            },
        )

    def run_noise_model_swap_counterfactual(
        self,
        spec: CircuitSpec,
        baseline_noise: NoiseConfig,
        new_noise_type: NoiseType,
        strength: Optional[float] = None,
        shots: int = 2048,
        seed: int = 42,
        num_seeds: int = 5,
    ) -> CounterfactualOutcome:
        """Answer: 'What would happen if the noise channel changed to `new_noise_type`?'"""
        s = baseline_noise.effective_intensity() * 0.5 if strength is None else float(strength)
        s = max(0.0, min(0.35, s))
        cf_noise = NoiseConfig.from_preset(new_noise_type, strength=s)
        question = f"What would happen if noise model changed from {baseline_noise.noise_type.value} to {new_noise_type.value}?"
        return self._execute_paired_counterfactual(
            question=question,
            intervention_type="noise_model_change",
            baseline_spec=spec,
            cf_spec=spec,
            baseline_noise=baseline_noise,
            cf_noise=cf_noise,
            shots=shots,
            seed=seed,
            num_seeds=num_seeds,
            extra_conditions={
                "baseline_noise_type": baseline_noise.noise_type.value,
                "counterfactual_noise_type": new_noise_type.value,
                "matched_strength": s,
            },
        )

    def run_circuit_transformation_counterfactual(
        self,
        baseline_spec: CircuitSpec,
        transformed_spec: CircuitSpec,
        noise_config: NoiseConfig,
        description: str = "circuit simplification / depth reduction",
        shots: int = 2048,
        seed: int = 42,
        num_seeds: int = 5,
    ) -> CounterfactualOutcome:
        """Answer: 'What would happen if the circuit were transformed / depth reduced?'"""
        a_before = analyze_circuit(baseline_spec.circuit)
        a_after = analyze_circuit(transformed_spec.circuit)
        question = (
            f"What would happen under {description} "
            f"(depth {a_before.circuit_depth} -> {a_after.circuit_depth}, "
            f"gates {a_before.gate_count} -> {a_after.gate_count})?"
        )
        return self._execute_paired_counterfactual(
            question=question,
            intervention_type="circuit_transformation",
            baseline_spec=baseline_spec,
            cf_spec=transformed_spec,
            baseline_noise=noise_config,
            cf_noise=noise_config,
            shots=shots,
            seed=seed,
            num_seeds=num_seeds,
            extra_conditions={
                "depth_before": a_before.circuit_depth,
                "depth_after": a_after.circuit_depth,
                "gates_before": a_before.gate_count,
                "gates_after": a_after.gate_count,
            },
        )

    def run_mitigation_counterfactual(
        self,
        spec: CircuitSpec,
        noise_config: NoiseConfig,
        mitigate_fn: Callable[[Dict[str, int], int], Dict[str, float]],
        mitigation_label: str = "measurement_error_mitigation",
        shots: int = 2048,
        seed: int = 42,
        num_seeds: int = 5,
    ) -> CounterfactualOutcome:
        """Answer: 'What would happen if error/measurement mitigation were applied?'"""
        seeds = [seed + i for i in range(max(2, num_seeds))]
        b_tvs: List[float] = []
        cf_tvs: List[float] = []
        b_succs: List[float] = []
        cf_succs: List[float] = []

        rep_ideal_counts: Dict[str, int] = {}
        rep_b_counts: Dict[str, int] = {}
        rep_cf_counts: Dict[str, int] = {}
        rep_b_m: Optional[DistributionMetrics] = None
        rep_cf_m: Optional[DistributionMetrics] = None

        for idx, s in enumerate(seeds):
            ideal = self.simulator.run_ideal(spec.circuit, shots=shots, seed=s)
            noisy = self.simulator.run_noisy(spec.circuit, noise_config, shots=shots, seed=s)
            mitigated_probs = mitigate_fn(noisy.counts, s)
            mitigated_counts = {k: int(round(v * shots)) for k, v in mitigated_probs.items() if v > 0}

            mb = evaluate_distribution_metrics(
                ideal.counts, noisy.counts, spec.expected_outcomes or None, spec.get_success_predicate()
            )
            mcf = evaluate_distribution_metrics(
                ideal.counts, mitigated_probs, spec.expected_outcomes or None, spec.get_success_predicate()
            )
            b_tvs.append(mb.tv_distance)
            cf_tvs.append(mcf.tv_distance)
            b_succs.append(mb.success_probability_noisy)
            cf_succs.append(mcf.success_probability_noisy)
            if idx == 0:
                rep_ideal_counts = ideal.counts
                rep_b_counts = noisy.counts
                rep_cf_counts = mitigated_counts
                rep_b_m = mb
                rep_cf_m = mcf

        mean_diff, _, ci_lo, ci_hi, p_val = _paired_statistics(b_tvs, cf_tvs)
        succ_diff = float(np.mean(cf_succs) - np.mean(b_succs))
        # Naive prediction assumes ideal readout cancellation recovers measurement_error_prob contribution
        predicted_tv_change = -min(rep_b_m.tv_distance, noise_config.measurement_error_prob * 1.5)
        return CounterfactualOutcome(
            question=f"What would happen if {mitigation_label} were applied?",
            intervention_type="error_mitigation",
            predicted_tv_change=float(predicted_tv_change),
            measured_tv_change=mean_diff,
            predicted_success_change=float(-predicted_tv_change * 0.8),
            measured_success_change=succ_diff,
            baseline_metrics=rep_b_m,
            counterfactual_metrics=rep_cf_m,
            baseline_counts=rep_b_counts,
            counterfactual_counts=rep_cf_counts,
            ideal_counts=rep_ideal_counts,
            ci_low=ci_lo,
            ci_high=ci_hi,
            p_value=p_val,
            num_seeds=len(seeds),
            experimental_conditions={
                "mitigation_method": mitigation_label,
                "shots": shots,
                "seeds": seeds,
            },
        )

    def _execute_paired_counterfactual(
        self,
        question: str,
        intervention_type: str,
        baseline_spec: CircuitSpec,
        cf_spec: CircuitSpec,
        baseline_noise: NoiseConfig,
        cf_noise: NoiseConfig,
        shots: int,
        seed: int,
        num_seeds: int,
        extra_conditions: Dict[str, Any],
    ) -> CounterfactualOutcome:
        seeds = [seed + i for i in range(max(2, num_seeds))]
        b_tvs: List[float] = []
        cf_tvs: List[float] = []
        b_succs: List[float] = []
        cf_succs: List[float] = []

        rep_ideal_counts: Dict[str, int] = {}
        rep_b_counts: Dict[str, int] = {}
        rep_cf_counts: Dict[str, int] = {}
        rep_b_m: Optional[DistributionMetrics] = None
        rep_cf_m: Optional[DistributionMetrics] = None

        for idx, s in enumerate(seeds):
            ideal_b = self.simulator.run_ideal(baseline_spec.circuit, shots=shots, seed=s)
            noisy_b = self.simulator.run_noisy(baseline_spec.circuit, baseline_noise, shots=shots, seed=s)
            ideal_cf = self.simulator.run_ideal(cf_spec.circuit, shots=shots, seed=s)
            noisy_cf = self.simulator.run_noisy(cf_spec.circuit, cf_noise, shots=shots, seed=s)

            mb = evaluate_distribution_metrics(
                ideal_b.counts, noisy_b.counts, baseline_spec.expected_outcomes or None, baseline_spec.get_success_predicate()
            )
            mcf = evaluate_distribution_metrics(
                ideal_cf.counts, noisy_cf.counts, cf_spec.expected_outcomes or None, cf_spec.get_success_predicate()
            )
            b_tvs.append(mb.tv_distance)
            cf_tvs.append(mcf.tv_distance)
            b_succs.append(mb.success_probability_noisy)
            cf_succs.append(mcf.success_probability_noisy)
            if idx == 0:
                rep_ideal_counts = ideal_b.counts
                rep_b_counts = noisy_b.counts
                rep_cf_counts = noisy_cf.counts
                rep_b_m = mb
                rep_cf_m = mcf

        mean_diff, _, ci_lo, ci_hi, p_val = _paired_statistics(b_tvs, cf_tvs)
        succ_diff = float(np.mean(cf_succs) - np.mean(b_succs))

        # Proportional linear scaling prediction from baseline TV & effective noise/gate ratio
        b_int = max(1e-9, baseline_noise.effective_intensity())
        cf_int = cf_noise.effective_intensity()
        b_gates = max(1, analyze_circuit(baseline_spec.circuit).gate_count)
        cf_gates = max(1, analyze_circuit(cf_spec.circuit).gate_count)
        scale = (cf_int / b_int) * (cf_gates / b_gates)
        pred_tv = rep_b_m.tv_distance * min(1.5, scale)
        pred_tv_change = float(pred_tv - rep_b_m.tv_distance)

        return CounterfactualOutcome(
            question=question,
            intervention_type=intervention_type,
            predicted_tv_change=pred_tv_change,
            measured_tv_change=mean_diff,
            predicted_success_change=float(-pred_tv_change * 0.8),
            measured_success_change=succ_diff,
            baseline_metrics=rep_b_m,
            counterfactual_metrics=rep_cf_m,
            baseline_counts=rep_b_counts,
            counterfactual_counts=rep_cf_counts,
            ideal_counts=rep_ideal_counts,
            ci_low=ci_lo,
            ci_high=ci_hi,
            p_value=p_val,
            num_seeds=len(seeds),
            experimental_conditions={
                "shots": shots,
                "seeds": seeds,
                **extra_conditions,
            },
        )
