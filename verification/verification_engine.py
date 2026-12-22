"""Independent Scientific Verification Engine assigning formal mathematical verdicts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import cirq

from config.experiment_config import NoiseConfig
from config.settings import get_settings
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import CircuitSpec
from core.quantum_simulator import QuantumSimulator
from verification.equivalence_checker import EquivalenceChecker, EquivalenceResult
from verification.statistical_validation import StatisticalValidationResult, StatisticalValidator


VERIFICATION_LABELS = (
    "VERIFIED_IMPROVEMENT",
    "PARTIAL_IMPROVEMENT",
    "NO_SIGNIFICANT_IMPROVEMENT",
    "FUNCTIONALITY_CHANGED",
    "INSUFFICIENT_EVIDENCE",
)


@dataclass
class VerificationReport:
    status: str
    equivalence: EquivalenceResult
    statistics: Optional[StatisticalValidationResult]
    depth_before: int
    depth_after: int
    gates_before: int
    gates_after: int
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "equivalence": self.equivalence.to_dict(),
            "statistics": self.statistics.to_dict() if self.statistics else None,
            "depth_before": self.depth_before,
            "depth_after": self.depth_after,
            "gates_before": self.gates_before,
            "gates_after": self.gates_after,
            "rationale": self.rationale,
        }


class VerificationEngine:
    """Independent auditor that never shares optimization logic with candidate generation."""

    def __init__(self, simulator: Optional[QuantumSimulator] = None) -> None:
        self.settings = get_settings()
        self.simulator = simulator or QuantumSimulator()
        self.equiv_checker = EquivalenceChecker()
        self.stat_validator = StatisticalValidator(simulator=self.simulator)

    def verify_candidate(
        self,
        baseline_spec: CircuitSpec,
        candidate_spec: CircuitSpec,
        noise_config: NoiseConfig,
        postprocess_fn: Optional[
            Callable[[cirq.Circuit, Dict[str, int], NoiseConfig, int], Dict[str, float]]
        ] = None,
        shots: int = 2048,
        base_seed: int = 1000,
        num_seeds: int = 5,
    ) -> VerificationReport:
        a_before = analyze_circuit(baseline_spec.circuit)
        a_after = analyze_circuit(candidate_spec.circuit)

        # Step 1: Mandatory exact equivalence gate
        equiv = self.equiv_checker.verify(baseline_spec.circuit, candidate_spec.circuit)
        if not equiv.passed:
            return VerificationReport(
                status="FUNCTIONALITY_CHANGED",
                equivalence=equiv,
                statistics=None,
                depth_before=a_before.circuit_depth,
                depth_after=a_after.circuit_depth,
                gates_before=a_before.gate_count,
                gates_after=a_after.gate_count,
                rationale=f"Rejected: {equiv.reason}",
            )

        if num_seeds < 3:
            return VerificationReport(
                status="INSUFFICIENT_EVIDENCE",
                equivalence=equiv,
                statistics=None,
                depth_before=a_before.circuit_depth,
                depth_after=a_after.circuit_depth,
                gates_before=a_before.gate_count,
                gates_after=a_after.gate_count,
                rationale="At least 3 independent replication seeds are required for verification.",
            )

        # Step 2: Independent multi-seed replication + unseen held-out noise generalization
        stat = self.stat_validator.validate(
            baseline_spec=baseline_spec,
            candidate_spec=candidate_spec,
            primary_noise=noise_config,
            postprocess_fn=postprocess_fn,
            shots=shots,
            base_seed=base_seed,
            num_seeds=num_seeds,
        )

        tv_improved = (
            stat.tv_delta_mean <= -self.settings.min_improvement_tv_reduction
            and stat.p_value_ttest < self.settings.significance_alpha
        )
        no_success_regression = stat.success_delta_mean >= -0.015
        heldout_improved = stat.heldout_tv_delta_mean <= -0.005
        structurally_simpler = (
            a_after.gate_count < a_before.gate_count
            or a_after.circuit_depth < a_before.circuit_depth
        )

        if tv_improved and no_success_regression and heldout_improved:
            status = "VERIFIED_IMPROVEMENT"
            rationale = (
                f"Equivalent (F_proc={equiv.process_fidelity:.8f}). TV improved by "
                f"{-stat.tv_delta_mean:.4f} (p={stat.p_value_ttest:.4g}) and generalized to "
                f"held-out noise ({stat.heldout_noise_label}: {-stat.heldout_tv_delta_mean:+.4f})."
            )
        elif (tv_improved and no_success_regression) or (
            stat.tv_delta_mean <= -0.005 and stat.p_value_ttest < 0.10 and no_success_regression
        ) or (structurally_simpler and stat.tv_delta_mean <= 0.005 and no_success_regression):
            status = "PARTIAL_IMPROVEMENT"
            rationale = (
                f"Equivalent (F_proc={equiv.process_fidelity:.8f}). Partial gain observed: "
                f"TV delta={stat.tv_delta_mean:+.4f} (p={stat.p_value_ttest:.4g}), "
                f"held-out TV delta={stat.heldout_tv_delta_mean:+.4f}, "
                f"gates {a_before.gate_count}->{a_after.gate_count}."
            )
        else:
            status = "NO_SIGNIFICANT_IMPROVEMENT"
            rationale = (
                f"Equivalent (F_proc={equiv.process_fidelity:.8f}), but no statistically significant "
                f"improvement detected (TV delta={stat.tv_delta_mean:+.4f}, p={stat.p_value_ttest:.4g})."
            )

        return VerificationReport(
            status=status,
            equivalence=equiv,
            statistics=stat,
            depth_before=a_before.circuit_depth,
            depth_after=a_after.circuit_depth,
            gates_before=a_before.gate_count,
            gates_after=a_after.gate_count,
            rationale=rationale,
        )
