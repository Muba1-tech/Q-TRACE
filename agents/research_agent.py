"""Agent 10: Research Intelligence Agent."""

from __future__ import annotations

from typing import Any, Dict

from agents.base_agent import BaseAgent, SharedExperimentState
from core.circuit_parser import circuit_to_qasm2


class ResearchIntelligenceAgent(BaseAgent):
    name = "Agent 10: Research Intelligence Agent"

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        supported_hyps = [h.to_dict() for h in state.hypotheses if h.status == "SUPPORTED"]
        verified_repairs = [
            {
                "candidate_name": c.candidate_name,
                "strategy": c.strategy,
                "status": state.verification_reports[c.strategy].status,
                "objective_score": c.objective_score,
                "tv_after": c.metrics.tv_distance,
                "gates_after": c.analysis.gate_count,
                "depth_after": c.analysis.circuit_depth,
            }
            for c in state.repair_candidates
            if c.strategy in state.verification_reports
        ]
        disagreements = [
            d.to_dict() for d in state.decisions if d.disagreement_flag
        ]

        best_verdict = "NO_VERIFIED_REPAIR"
        if state.selected_verified_repair is not None:
            best_strat = state.selected_verified_repair.strategy
            best_verdict = state.verification_reports[best_strat].status

        summary: Dict[str, Any] = {
            "experiment_id": state.experiment_id,
            "algorithm": state.spec.algorithm,
            "circuit_name": state.spec.name,
            "noise_type": state.noise_config.noise_type.value,
            "noise_intensity": state.noise_config.effective_intensity(),
            "shots": state.shots,
            "seed": state.seed,
            "baseline_metrics": state.failure_metrics.to_dict() if state.failure_metrics else {},
            "supported_causal_hypotheses": supported_hyps,
            "counterfactual_count": len(state.counterfactuals),
            "repair_verification_table": verified_repairs,
            "final_verdict": best_verdict,
            "recommended_repair": (
                state.selected_verified_repair.candidate_name
                if state.selected_verified_repair
                else "Retain baseline circuit (no verified improvement found)"
            ),
            "disagreements_logged": len(disagreements),
            "recovery_events": list(state.recovery_events),
            "baseline_qasm": circuit_to_qasm2(state.spec.circuit),
        }
        state.research_summary = summary
        state.log_decision(
            agent_name=self.name,
            action="synthesize_research_evidence",
            summary=(
                f"Compiled research record for {state.experiment_id}: final_verdict={best_verdict}, "
                f"{len(supported_hyps)} supported causal hypothesis(es), "
                f"{len(disagreements)} inter-agent disagreement(s)."
            ),
            payload=summary,
        )
        return state
