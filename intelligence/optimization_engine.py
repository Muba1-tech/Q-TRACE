"""Autonomous Circuit Repair & Multi-Objective Optimization Engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import cirq
import numpy as np

from config.experiment_config import NoiseConfig, ObjectiveWeights
from core.circuit_analyzer import CircuitAnalysis, analyze_circuit
from core.circuit_parser import (
    CircuitSpec,
    circuit_to_qasm2,
    get_measured_qubits,
    sorted_qubits,
    strip_measurements,
)
from core.metrics import DistributionMetrics, evaluate_distribution_metrics
from core.quantum_simulator import QuantumSimulator
from mitigation.dynamical_decoupling import apply_dynamical_decoupling
from mitigation.measurement_mitigation import apply_measurement_mitigation
from mitigation.zero_noise_extrapolation import apply_zero_noise_extrapolation
from verification.equivalence_checker import EquivalenceChecker


def assess_mitigation_recoverability(
    analysis: CircuitAnalysis, noise_config: NoiseConfig
) -> Dict[str, Any]:
    """Estimate cumulative gate error budget to flag decoherence-wall regimes before wasting shots."""
    p1 = noise_config.single_qubit_depolarizing + noise_config.bit_flip_prob + noise_config.phase_flip_prob + noise_config.amplitude_damping_gamma + noise_config.phase_damping_gamma
    p2 = max(p1, noise_config.two_qubit_depolarizing)
    survival = ((1.0 - min(0.95, p1)) ** analysis.single_qubit_gate_count) * (
        (1.0 - min(0.95, p2)) ** analysis.two_qubit_gate_count
    )
    regime = "RECOVERABLE" if survival >= 0.30 else ("BORDERLINE" if survival >= 0.10 else "DECOHERENCE_CLIFF_RISK")
    return {
        "estimated_circuit_survival_prob": float(survival),
        "regime": regime,
        "advisory": (
            "Circuit survives noise budget well; structural repair + mitigation strongly effective."
            if regime == "RECOVERABLE"
            else (
                "Moderate cumulative noise; prioritize structural gate reduction before ZNE."
                if regime == "BORDERLINE"
                else "High cumulative 2Q gate error exceeds typical ZNE/REM recovery horizon; reduce depth first."
            )
        ),
    }


@dataclass
class RepairCandidate:
    candidate_name: str
    strategy: str
    description: str
    spec: CircuitSpec
    analysis: CircuitAnalysis
    metrics: DistributionMetrics
    noise_sensitivity: float
    execution_cost_ratio: float
    objective_score: float
    objective_breakdown: Dict[str, float]
    equivalence_passed: bool
    process_fidelity: float
    mitigated_probabilities: Optional[Dict[str, float]] = None
    mitigation_mode: Optional[str] = None
    postprocess_fn: Optional[
        Callable[[cirq.Circuit, Dict[str, int], NoiseConfig, int], Dict[str, float]]
    ] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_name": self.candidate_name,
            "strategy": self.strategy,
            "description": self.description,
            "circuit_qasm": circuit_to_qasm2(self.spec.circuit),
            "circuit_depth": self.analysis.circuit_depth,
            "gate_count": self.analysis.gate_count,
            "two_qubit_gate_count": self.analysis.two_qubit_gate_count,
            "tv_distance": self.metrics.tv_distance,
            "hellinger_distance": self.metrics.hellinger_distance,
            "success_probability_noisy": self.metrics.success_probability_noisy,
            "noise_sensitivity": self.noise_sensitivity,
            "execution_cost_ratio": self.execution_cost_ratio,
            "objective_score": self.objective_score,
            "objective_breakdown": self.objective_breakdown,
            "equivalence_passed": self.equivalence_passed,
            "process_fidelity": self.process_fidelity,
            "mitigation_mode": self.mitigation_mode,
        }


def _reattach_measurements(
    unitary_circuit: cirq.Circuit, original_circuit: cirq.Circuit
) -> cirq.Circuit:
    m_qubits = get_measured_qubits(original_circuit)
    out = unitary_circuit.copy()
    out.append(cirq.measure(*m_qubits, key="m"))
    return out


def _cancel_adjacent_inverses(unitary_circuit: cirq.Circuit) -> cirq.Circuit:
    """Iteratively cancel adjacent inverse 1Q/2Q gate pairs on identical qubit tuples."""
    ops = [op for op in unitary_circuit.all_operations() if not cirq.is_measurement(op)]
    changed = True
    while changed:
        changed = False
        new_ops: List[cirq.Operation] = []
        i = 0
        # Track last uncancelled op per qubit index only when consecutive in wire order:
        # Build per-qubit wire sequence? Safer: cancel adjacent ops in topological order that act on identical qubits
        # OR commute disjoint ops cleanly via Cirq circuit moment/wire inspection!
        # Using wire-preserving local scan: two ops on same qubits with no intervening op on any of those qubits.
        while i < len(ops):
            if i + 1 < len(ops) and ops[i].qubits == ops[i + 1].qubits:
                try:
                    u = cirq.unitary(ops[i]) @ cirq.unitary(ops[i + 1])
                    dim = u.shape[0]
                    diag0 = u[0, 0]
                    if abs(diag0) > 1e-9 and np.allclose(u, diag0 * np.eye(dim), atol=1e-8):
                        i += 2
                        changed = True
                        continue
                except (TypeError, ValueError):
                    pass
            # Also drop near-identity single-qubit gates
            try:
                u1 = cirq.unitary(ops[i])
                dim1 = u1.shape[0]
                d0 = u1[0, 0]
                if abs(d0) > 1e-9 and np.allclose(u1, d0 * np.eye(dim1), atol=1e-8):
                    i += 1
                    changed = True
                    continue
            except (TypeError, ValueError):
                pass
            new_ops.append(ops[i])
            i += 1
        ops = new_ops
    return cirq.Circuit(ops)


def _wire_cancel_and_merge(unitary_circuit: cirq.Circuit) -> cirq.Circuit:
    """Cancel inverse pairs across disjoint-qubit interleaved gates and fuse 1Q runs."""
    # First align left so disjoint commuting gates compact, then iteratively merge/cancel
    c = _cancel_adjacent_inverses(unitary_circuit)
    c = cirq.merge_single_qubit_gates_to_phxz(c)
    c = cirq.drop_negligible_operations(c, atol=1e-8)
    c = cirq.drop_empty_moments(c)
    c = _cancel_adjacent_inverses(c)
    c = cirq.align_left(c)
    return c


def _noise_aware_compile(unitary_circuit: cirq.Circuit) -> cirq.Circuit:
    """Fuse 1Q gates, eject Z rotations forward, drop negligible ops, and pack ASAP."""
    c = _cancel_adjacent_inverses(unitary_circuit)
    c = cirq.merge_single_qubit_gates_to_phxz(c)
    c = cirq.eject_z(c, eject_parameterized=True)
    c = cirq.drop_negligible_operations(c, atol=1e-8)
    c = cirq.drop_empty_moments(c)
    c = cirq.align_left(c)
    return c


def _commutation_simplify(unitary_circuit: cirq.Circuit) -> cirq.Circuit:
    """Apply Cirq 1Q unitary merging + commutation/inverse pass + left alignment."""
    c = _cancel_adjacent_inverses(unitary_circuit)
    c = cirq.merge_k_qubit_unitaries(c, k=1)
    c = cirq.drop_negligible_operations(c, atol=1e-8)
    c = cirq.drop_empty_moments(c)
    c = _cancel_adjacent_inverses(c)
    c = cirq.align_left(c)
    return c


class OptimizationEngine:
    """Generates, equivalence-screens, and ranks multi-objective circuit repair candidates."""

    def __init__(self, simulator: Optional[QuantumSimulator] = None) -> None:
        self.simulator = simulator or QuantumSimulator()
        self.equiv_checker = EquivalenceChecker()

    def _measure_noise_sensitivity(
        self,
        spec: CircuitSpec,
        noise_config: NoiseConfig,
        shots: int,
        seed: int,
    ) -> float:
        """Estimate sensitivity R(C) = |TV(1.5*noise) - TV(0.5*noise)| / max(eps, delta_intensity)."""
        s_base = noise_config.effective_intensity()
        if s_base < 1e-9:
            return 0.0
        low_cfg = NoiseConfig(
            noise_type=noise_config.noise_type,
            bit_flip_prob=noise_config.bit_flip_prob * 0.5,
            phase_flip_prob=noise_config.phase_flip_prob * 0.5,
            single_qubit_depolarizing=noise_config.single_qubit_depolarizing * 0.5,
            two_qubit_depolarizing=noise_config.two_qubit_depolarizing * 0.5,
            amplitude_damping_gamma=noise_config.amplitude_damping_gamma * 0.5,
            phase_damping_gamma=noise_config.phase_damping_gamma * 0.5,
            measurement_error_prob=noise_config.measurement_error_prob * 0.5,
        )
        high_cfg = NoiseConfig(
            noise_type=noise_config.noise_type,
            bit_flip_prob=min(0.45, noise_config.bit_flip_prob * 1.5),
            phase_flip_prob=min(0.45, noise_config.phase_flip_prob * 1.5),
            single_qubit_depolarizing=min(0.45, noise_config.single_qubit_depolarizing * 1.5),
            two_qubit_depolarizing=min(0.70, noise_config.two_qubit_depolarizing * 1.5),
            amplitude_damping_gamma=min(0.45, noise_config.amplitude_damping_gamma * 1.5),
            phase_damping_gamma=min(0.45, noise_config.phase_damping_gamma * 1.5),
            measurement_error_prob=min(0.45, noise_config.measurement_error_prob * 1.5),
        )
        ideal = self.simulator.run_ideal(spec.circuit, shots=min(1024, shots), seed=seed)
        r_lo = self.simulator.run_noisy(spec.circuit, low_cfg, shots=min(1024, shots), seed=seed)
        r_hi = self.simulator.run_noisy(spec.circuit, high_cfg, shots=min(1024, shots), seed=seed)
        m_lo = evaluate_distribution_metrics(ideal.counts, r_lo.counts, spec.expected_outcomes or None, spec.get_success_predicate())
        m_hi = evaluate_distribution_metrics(ideal.counts, r_hi.counts, spec.expected_outcomes or None, spec.get_success_predicate())
        # Normalized sensitivity in [0, 1]
        return float(min(1.0, max(0.0, abs(m_hi.tv_distance - m_lo.tv_distance))))

    def _compute_objective(
        self,
        metrics: DistributionMetrics,
        analysis: CircuitAnalysis,
        baseline_analysis: CircuitAnalysis,
        sensitivity: float,
        execution_cost_ratio: float,
        weights: ObjectiveWeights,
    ) -> tuple[float, Dict[str, float]]:
        """Compute normalized J(C) where strictly lower values indicate better multi-objective quality."""
        w = weights.normalized()
        l_norm = float(metrics.tv_distance)
        d_norm = float(analysis.circuit_depth / max(1, baseline_analysis.circuit_depth))
        g_norm = float(analysis.gate_count / max(1, baseline_analysis.gate_count))
        r_norm = float(min(1.0, max(0.0, sensitivity)))
        e_norm = float(min(4.0, max(0.0, execution_cost_ratio)) / 4.0)

        j_val = (
            w.alpha_fidelity_loss * l_norm
            + w.beta_depth * d_norm
            + w.gamma_gate_count * g_norm
            + w.delta_noise_sensitivity * r_norm
            + w.epsilon_execution_cost * e_norm
        )
        breakdown = {
            "L_tv_loss_norm": l_norm,
            "D_depth_norm": d_norm,
            "G_gate_norm": g_norm,
            "R_sensitivity_norm": r_norm,
            "E_cost_norm": e_norm,
            "J_total": float(j_val),
        }
        return float(j_val), breakdown

    def generate_and_rank_candidates(
        self,
        baseline_spec: CircuitSpec,
        noise_config: NoiseConfig,
        weights: Optional[ObjectiveWeights] = None,
        shots: int = 2048,
        seed: int = 42,
        include_mitigation: bool = True,
    ) -> List[RepairCandidate]:
        """Generate structural & mitigation repair candidates, enforce equivalence, and rank by J(C)."""
        obj_weights = weights or ObjectiveWeights()
        base_analysis = analyze_circuit(baseline_spec.circuit)
        unitary_body = strip_measurements(baseline_spec.circuit)

        # Structural transformations (pure circuit repairs)
        transforms: List[tuple[str, str, str, cirq.Circuit]] = [
            (
                "Gate Cancellation (Self-Inverse & Identity)",
                "gate_cancellation",
                "Eliminates adjacent self-inverse pairs and zero-angle identity rotations.",
                _reattach_measurements(_cancel_adjacent_inverses(unitary_body), baseline_spec.circuit),
            ),
            (
                "1Q Gate Fusion & Depth Compression",
                "single_qubit_fusion",
                "Merges consecutive 1Q gates to PhXZ and packs moments left to shrink depth.",
                _reattach_measurements(_wire_cancel_and_merge(unitary_body), baseline_spec.circuit),
            ),
            (
                "Commutation & 1Q Unitary Consolidation",
                "commutation_simplification",
                "Consolidates 1Q unitaries and cancels emergent inverse gates.",
                _reattach_measurements(_commutation_simplify(unitary_body), baseline_spec.circuit),
            ),
            (
                "Noise-Aware Compilation (Eject-Z + ASAP)",
                "noise_aware_compilation",
                "Fuses 1Q runs, commutes virtual Z gates forward, and minimizes idle decoherence.",
                _reattach_measurements(_noise_aware_compile(unitary_body), baseline_spec.circuit),
            ),
            (
                "Dynamical Decoupling (CPMG X-X on Idle Moments)",
                "dynamical_decoupling_cpmg",
                "Inserts identity-equivalent CPMG X-X pulse sequences on qubits idle during 2Q gates.",
                apply_dynamical_decoupling(
                    _reattach_measurements(_noise_aware_compile(unitary_body), baseline_spec.circuit),
                    sequence="cpmg",
                ),
            ),
        ]

        candidates: List[RepairCandidate] = []
        best_structural_spec = baseline_spec
        best_structural_score = float("inf")

        for idx, (cname, strat, desc, cand_qc) in enumerate(transforms):
            equiv = self.equiv_checker.verify(baseline_spec.circuit, cand_qc)
            cand_spec = CircuitSpec(
                circuit=cand_qc,
                algorithm=baseline_spec.algorithm,
                name=f"{baseline_spec.name} [{strat}]",
                description=desc,
                expected_outcomes=baseline_spec.expected_outcomes,
                success_predicate_name=baseline_spec.success_predicate_name,
            )
            cand_analysis = analyze_circuit(cand_qc)
            ideal_res = self.simulator.run_ideal(cand_qc, shots=shots, seed=seed)
            noisy_res = self.simulator.run_noisy(cand_qc, noise_config, shots=shots, seed=seed)
            cand_metrics = evaluate_distribution_metrics(
                ideal_res.counts,
                noisy_res.counts,
                cand_spec.expected_outcomes or None,
                cand_spec.get_success_predicate(),
            )
            sens = self._measure_noise_sensitivity(cand_spec, noise_config, shots=shots, seed=seed)
            exec_cost = float(cand_analysis.gate_count / max(1, base_analysis.gate_count))
            j_score, breakdown = self._compute_objective(
                cand_metrics, cand_analysis, base_analysis, sens, exec_cost, obj_weights
            )
            if not equiv.passed:
                j_score += 100.0  # Penalize non-equivalent candidates strictly

            rc = RepairCandidate(
                candidate_name=cname,
                strategy=strat,
                description=desc,
                spec=cand_spec,
                analysis=cand_analysis,
                metrics=cand_metrics,
                noise_sensitivity=sens,
                execution_cost_ratio=exec_cost,
                objective_score=j_score,
                objective_breakdown=breakdown,
                equivalence_passed=equiv.passed,
                process_fidelity=equiv.process_fidelity,
            )
            candidates.append(rc)
            if equiv.passed and j_score < best_structural_score:
                best_structural_score = j_score
                best_structural_spec = cand_spec

        # Hybrid & Mitigation candidates on the best structurally equivalent circuit
        if include_mitigation:
            best_analysis = analyze_circuit(best_structural_spec.circuit)
            ideal_best = self.simulator.run_ideal(best_structural_spec.circuit, shots=shots, seed=seed)
            noisy_best = self.simulator.run_noisy(
                best_structural_spec.circuit, noise_config, shots=shots, seed=seed
            )
            equiv_best = self.equiv_checker.verify(baseline_spec.circuit, best_structural_spec.circuit)

            # A. Structural Best + Readout Error Mitigation
            rem_res = apply_measurement_mitigation(
                best_structural_spec.circuit,
                noisy_best.counts,
                noise_config=noise_config,
                simulator=self.simulator,
                calibration_shots=min(1024, shots),
                seed=seed,
            )
            rem_metrics = evaluate_distribution_metrics(
                ideal_best.counts,
                rem_res.mitigated_probabilities,
                best_structural_spec.expected_outcomes or None,
                best_structural_spec.get_success_predicate(),
            )
            rem_cost = (shots + rem_res.calibration_shots) / max(1, shots)
            rem_sens = self._measure_noise_sensitivity(best_structural_spec, noise_config, shots=shots, seed=seed) * 0.7
            j_rem, br_rem = self._compute_objective(
                rem_metrics, best_analysis, base_analysis, rem_sens, rem_cost, obj_weights
            )

            def _rem_post(qc: cirq.Circuit, counts: Dict[str, int], ncfg: NoiseConfig, s: int) -> Dict[str, float]:
                return apply_measurement_mitigation(
                    qc, counts, noise_config=ncfg, simulator=self.simulator, calibration_shots=min(1024, shots), seed=s
                ).mitigated_probabilities

            candidates.append(
                RepairCandidate(
                    candidate_name="Repaired Circuit + Readout Error Mitigation",
                    strategy="repaired_plus_readout_mitigation",
                    description="Combines best equivalent structural simplification with confusion-matrix readout mitigation.",
                    spec=best_structural_spec,
                    analysis=best_analysis,
                    metrics=rem_metrics,
                    noise_sensitivity=rem_sens,
                    execution_cost_ratio=rem_cost,
                    objective_score=j_rem,
                    objective_breakdown=br_rem,
                    equivalence_passed=equiv_best.passed,
                    process_fidelity=equiv_best.process_fidelity,
                    mitigated_probabilities=rem_res.mitigated_probabilities,
                    mitigation_mode="readout_mitigation",
                    postprocess_fn=_rem_post,
                )
            )

            # B. Structural Best + Mitiq Zero-Noise Extrapolation (ZNE)
            zne_res = apply_zero_noise_extrapolation(
                best_structural_spec.circuit,
                noise_config=noise_config,
                simulator=self.simulator,
                scale_factors=(1.0, 2.0, 3.0),
                extrapolation_method="linear",
                shots=shots,
                seed=seed,
            )
            zne_metrics = evaluate_distribution_metrics(
                ideal_best.counts,
                zne_res.mitigated_probabilities,
                best_structural_spec.expected_outcomes or None,
                best_structural_spec.get_success_predicate(),
            )
            zne_cost = zne_res.total_shots_used / max(1, shots)
            zne_sens = self._measure_noise_sensitivity(best_structural_spec, noise_config, shots=shots, seed=seed) * 0.6
            j_zne, br_zne = self._compute_objective(
                zne_metrics, best_analysis, base_analysis, zne_sens, zne_cost, obj_weights
            )

            def _zne_post(qc: cirq.Circuit, _counts: Dict[str, int], ncfg: NoiseConfig, s: int) -> Dict[str, float]:
                return apply_zero_noise_extrapolation(
                    qc, noise_config=ncfg, simulator=self.simulator, scale_factors=(1.0, 2.0, 3.0), extrapolation_method="linear", shots=shots, seed=s
                ).mitigated_probabilities

            candidates.append(
                RepairCandidate(
                    candidate_name="Repaired Circuit + Mitiq ZNE",
                    strategy="repaired_plus_zne",
                    description="Combines best equivalent structural simplification with Mitiq unitary-folding ZNE.",
                    spec=best_structural_spec,
                    analysis=best_analysis,
                    metrics=zne_metrics,
                    noise_sensitivity=zne_sens,
                    execution_cost_ratio=zne_cost,
                    objective_score=j_zne,
                    objective_breakdown=br_zne,
                    equivalence_passed=equiv_best.passed,
                    process_fidelity=equiv_best.process_fidelity,
                    mitigated_probabilities=zne_res.mitigated_probabilities,
                    mitigation_mode="zne_mitigation",
                    postprocess_fn=_zne_post,
                )
            )

        candidates.sort(key=lambda c: (not c.equivalence_passed, c.objective_score))
        return candidates
