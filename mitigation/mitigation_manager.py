"""Unified error mitigation orchestrator comparing Readout Mitigation, ZNE, and Combined."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.experiment_config import NoiseConfig
from core.circuit_parser import CircuitSpec
from core.metrics import DistributionMetrics, evaluate_distribution_metrics
from core.quantum_simulator import QuantumSimulator
from mitigation.measurement_mitigation import apply_measurement_mitigation
from mitigation.pauli_twirling import run_pauli_twirling
from mitigation.sparse_readout import apply_sparse_readout_mitigation
from mitigation.zero_noise_extrapolation import apply_zero_noise_extrapolation


@dataclass
class MitigationEvaluation:
    method_name: str
    mitigated_probabilities: Dict[str, float]
    baseline_metrics: DistributionMetrics
    mitigated_metrics: DistributionMetrics
    tv_reduction: float
    success_gain: float
    shots_overhead: int
    time_overhead_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method_name": self.method_name,
            "baseline_tv": self.baseline_metrics.tv_distance,
            "mitigated_tv": self.mitigated_metrics.tv_distance,
            "tv_reduction": self.tv_reduction,
            "baseline_success": self.baseline_metrics.success_probability_noisy,
            "mitigated_success": self.mitigated_metrics.success_probability_noisy,
            "success_gain": self.success_gain,
            "shots_overhead": self.shots_overhead,
            "time_overhead_ms": self.time_overhead_ms,
        }


class MitigationManager:
    """Applies and benchmarks supported mitigation methods against unmitigated noisy results."""

    def __init__(self, simulator: Optional[QuantumSimulator] = None) -> None:
        self.simulator = simulator or QuantumSimulator()

    def evaluate_all_methods(
        self,
        spec: CircuitSpec,
        noise_config: NoiseConfig,
        shots: int = 2048,
        seed: int = 42,
    ) -> List[MitigationEvaluation]:
        ideal_res = self.simulator.run_ideal(spec.circuit, shots=shots, seed=seed)
        noisy_res = self.simulator.run_noisy(spec.circuit, noise_config, shots=shots, seed=seed)
        base_m = evaluate_distribution_metrics(
            ideal_res.counts,
            noisy_res.counts,
            spec.expected_outcomes or None,
            spec.get_success_predicate(),
        )

        evaluations: List[MitigationEvaluation] = []

        # 1. Measurement Error Mitigation (Readout Calibration + Inversion)
        rem_res = apply_measurement_mitigation(
            spec.circuit,
            noisy_res.counts,
            noise_config=noise_config,
            simulator=self.simulator,
            calibration_shots=min(1024, shots),
            seed=seed,
        )
        rem_m = evaluate_distribution_metrics(
            ideal_res.counts,
            rem_res.mitigated_probabilities,
            spec.expected_outcomes or None,
            spec.get_success_predicate(),
        )
        evaluations.append(
            MitigationEvaluation(
                method_name="Readout Error Mitigation (Tensored Matrix Inversion)",
                mitigated_probabilities=rem_res.mitigated_probabilities,
                baseline_metrics=base_m,
                mitigated_metrics=rem_m,
                tv_reduction=base_m.tv_distance - rem_m.tv_distance,
                success_gain=rem_m.success_probability_noisy - base_m.success_probability_noisy,
                shots_overhead=rem_res.calibration_shots,
                time_overhead_ms=rem_res.overhead_ms,
            )
        )

        # 2. Zero-Noise Extrapolation (Mitiq Unitary Folding + Linear/Richardson)
        zne_res = apply_zero_noise_extrapolation(
            spec.circuit,
            noise_config=noise_config,
            simulator=self.simulator,
            scale_factors=(1.0, 2.0, 3.0),
            extrapolation_method="linear",
            shots=shots,
            seed=seed,
        )
        zne_m = evaluate_distribution_metrics(
            ideal_res.counts,
            zne_res.mitigated_probabilities,
            spec.expected_outcomes or None,
            spec.get_success_predicate(),
        )
        evaluations.append(
            MitigationEvaluation(
                method_name="Zero-Noise Extrapolation (Mitiq Folding, Linear)",
                mitigated_probabilities=zne_res.mitigated_probabilities,
                baseline_metrics=base_m,
                mitigated_metrics=zne_m,
                tv_reduction=base_m.tv_distance - zne_m.tv_distance,
                success_gain=zne_m.success_probability_noisy - base_m.success_probability_noisy,
                shots_overhead=zne_res.total_shots_used - shots,
                time_overhead_ms=zne_res.overhead_ms,
            )
        )

        # 3. Combined ZNE + Readout Error Mitigation (apply REM to ZNE extrapolated distribution)
        zne_counts = {
            k: max(1, int(round(v * shots)))
            for k, v in zne_res.mitigated_probabilities.items()
            if v > 1e-6
        }
        comb_rem = apply_measurement_mitigation(
            spec.circuit,
            zne_counts,
            noise_config=noise_config,
            simulator=self.simulator,
            calibration_shots=min(1024, shots),
            seed=seed + 100,
        )
        comb_m = evaluate_distribution_metrics(
            ideal_res.counts,
            comb_rem.mitigated_probabilities,
            spec.expected_outcomes or None,
            spec.get_success_predicate(),
        )
        evaluations.append(
            MitigationEvaluation(
                method_name="Combined (ZNE + Readout Mitigation)",
                mitigated_probabilities=comb_rem.mitigated_probabilities,
                baseline_metrics=base_m,
                mitigated_metrics=comb_m,
                tv_reduction=base_m.tv_distance - comb_m.tv_distance,
                success_gain=comb_m.success_probability_noisy - base_m.success_probability_noisy,
                shots_overhead=(zne_res.total_shots_used - shots) + comb_rem.calibration_shots,
                time_overhead_ms=zne_res.overhead_ms + comb_rem.overhead_ms,
            )
        )

        # 4. Sparse Subspace Readout Mitigation (M3-style)
        sp_res = apply_sparse_readout_mitigation(
            spec.circuit,
            noisy_res.counts,
            noise_config=noise_config,
            simulator=self.simulator,
            calibration_shots=min(1024, shots),
            seed=seed + 200,
        )
        sp_m = evaluate_distribution_metrics(
            ideal_res.counts,
            sp_res.mitigated_probabilities,
            spec.expected_outcomes or None,
            spec.get_success_predicate(),
        )
        evaluations.append(
            MitigationEvaluation(
                method_name=f"Sparse Subspace Readout (M3-style, |S|={sp_res.subspace_size})",
                mitigated_probabilities=sp_res.mitigated_probabilities,
                baseline_metrics=base_m,
                mitigated_metrics=sp_m,
                tv_reduction=base_m.tv_distance - sp_m.tv_distance,
                success_gain=sp_m.success_probability_noisy - base_m.success_probability_noisy,
                shots_overhead=sp_res.calibration_shots,
                time_overhead_ms=sp_res.overhead_ms,
            )
        )

        # 5. Pauli Twirling (Randomized Compiling)
        tw_res = run_pauli_twirling(
            spec.circuit,
            noise_config=noise_config,
            simulator=self.simulator,
            num_twirls=6,
            shots=shots,
            seed=seed + 300,
        )
        tw_m = evaluate_distribution_metrics(
            ideal_res.counts,
            tw_res.mitigated_probabilities,
            spec.expected_outcomes or None,
            spec.get_success_predicate(),
        )
        evaluations.append(
            MitigationEvaluation(
                method_name="Pauli Twirling (Randomized Compiling, 6 frames)",
                mitigated_probabilities=tw_res.mitigated_probabilities,
                baseline_metrics=base_m,
                mitigated_metrics=tw_m,
                tv_reduction=base_m.tv_distance - tw_m.tv_distance,
                success_gain=tw_m.success_probability_noisy - base_m.success_probability_noisy,
                shots_overhead=max(0, tw_res.total_shots_used - shots),
                time_overhead_ms=tw_res.overhead_ms,
            )
        )

        evaluations.sort(key=lambda e: e.tv_reduction, reverse=True)
        return evaluations
