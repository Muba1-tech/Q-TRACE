"""Causal hypothesis formulation and experimental falsification manager."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from config.experiment_config import NoiseConfig
from core.circuit_analyzer import CircuitAnalysis
from core.metrics import DistributionMetrics
from intelligence.intervention_engine import InterventionResult


@dataclass
class CausalHypothesis:
    hypothesis_id: str
    statement: str
    target_factor: str
    status: str  # "SUPPORTED" | "PARTIALLY_SUPPORTED" | "REFUTED" | "UNTESTED"
    evidence_summary: str
    estimated_effect: float
    p_value: float
    attribution_fraction: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "statement": self.statement,
            "target_factor": self.target_factor,
            "status": self.status,
            "evidence_summary": self.evidence_summary,
            "estimated_effect": self.estimated_effect,
            "p_value": self.p_value,
            "attribution_fraction": self.attribution_fraction,
        }


class HypothesisManager:
    """Generates testable failure hypotheses and adjudicates them strictly from intervention evidence."""

    def evaluate_hypotheses(
        self,
        analysis: CircuitAnalysis,
        noise_config: NoiseConfig,
        metrics: DistributionMetrics,
        interventions: List[InterventionResult],
    ) -> List[CausalHypothesis]:
        by_factor = {iv.factor_name: iv for iv in interventions}
        hypotheses: List[CausalHypothesis] = []
        idx = 1

        # Evaluate each tested noise factor hypothesis
        factor_descriptions = {
            "depolarizing_prob": "Gate depolarizing noise (1Q/2Q) is a causal driver of output TV degradation.",
            "measurement_error_prob": "Readout bit-flip error is a causal driver of measurement distortion.",
            "bit_flip_prob": "Bit-flip Pauli-X channel errors causally shift computational populations.",
            "phase_flip_prob": "Phase-flip Pauli-Z errors causally degrade coherent interference.",
            "amplitude_damping_gamma": "Energy relaxation (T1 amplitude damping) causally biases outputs toward |0>.",
            "phase_damping_gamma": "Pure dephasing (T2 phase damping) causally impairs phase-sensitive gates.",
            "noise_intensity": "Overall noise intensity monotonically drives total variation degradation.",
            "circuit_depth": "Unnecessary circuit depth / redundant gates amplify cumulative noise degradation.",
        }

        for factor, iv in by_factor.items():
            desc = factor_descriptions.get(
                factor, f"Intervening on {factor} causally alters circuit output fidelity."
            )
            # Negative estimated_effect on tv_distance when ablating/reducing factor means reducing it improves TV
            tv_reduction = -iv.estimated_effect
            if iv.p_value < 0.05 and tv_reduction >= 0.02 and iv.attribution_fraction >= 0.15:
                status = "SUPPORTED"
            elif iv.p_value < 0.10 and tv_reduction > 0.005:
                status = "PARTIALLY_SUPPORTED"
            else:
                status = "REFUTED"

            hypotheses.append(
                CausalHypothesis(
                    hypothesis_id=f"H{idx}",
                    statement=desc,
                    target_factor=factor,
                    status=status,
                    evidence_summary=(
                        f"do({factor}: {iv.baseline_value} -> {iv.intervened_value}) changed TV by "
                        f"{iv.estimated_effect:+.4f} (95% CI [{iv.ci_low:+.4f}, {iv.ci_high:+.4f}], "
                        f"p={iv.p_value:.4g}, attribution={iv.attribution_fraction * 100:.1f}%)."
                    ),
                    estimated_effect=iv.estimated_effect,
                    p_value=iv.p_value,
                    attribution_fraction=iv.attribution_fraction,
                )
            )
            idx += 1

        # Add structural optimization hypothesis if redundancies detected and not yet tested via intervention
        if analysis.optimization_opportunities and "circuit_depth" not in by_factor:
            hypotheses.append(
                CausalHypothesis(
                    hypothesis_id=f"H{idx}",
                    statement=(
                        f"Detected {len(analysis.optimization_opportunities)} structural gate redundancies "
                        f"(depth={analysis.circuit_depth}, gates={analysis.gate_count}) contributing to error accumulation."
                    ),
                    target_factor="circuit_depth",
                    status="UNTESTED",
                    evidence_summary="Candidate for structural repair + paired counterfactual verification.",
                    estimated_effect=0.0,
                    p_value=1.0,
                    attribution_fraction=0.0,
                )
            )

        return hypotheses
