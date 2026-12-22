"""Agent 5: Causal Intelligence Agent."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from agents.base_agent import BaseAgent, SharedExperimentState
from intelligence.causal_graph import CausalDependencyGraph
from intelligence.hypothesis_manager import HypothesisManager
from intelligence.intervention_engine import InterventionEngine


class CausalIntelligenceAgent(BaseAgent):
    name = "Agent 5: Causal Intelligence Agent"

    def __init__(
        self,
        intervention_engine: Optional[InterventionEngine] = None,
        hypothesis_manager: Optional[HypothesisManager] = None,
    ) -> None:
        self.intervention_engine = intervention_engine or InterventionEngine()
        self.hypothesis_manager = hypothesis_manager or HypothesisManager()

    def run(
        self,
        state: SharedExperimentState,
        historical_experiments: Optional[List[Dict[str, Any]]] = None,
    ) -> SharedExperimentState:
        dag = CausalDependencyGraph()
        corr_summary: Dict[str, Any] = {}
        if historical_experiments and len(historical_experiments) >= 3:
            corr_summary = dag.update_from_observational_history(historical_experiments)

        interventions = self.intervention_engine.run_factor_ablation_suite(
            spec=state.spec,
            baseline_noise=state.noise_config,
            shots=min(1024, state.shots),
            base_seed=state.seed + 100,
            num_seeds=min(4, state.num_verification_seeds),
        )
        dag.update_from_interventions(
            [iv.to_dict() for iv in interventions], experiment_id=state.experiment_id
        )

        hypotheses = []
        if state.circuit_analysis is not None and state.failure_metrics is not None:
            hypotheses = self.hypothesis_manager.evaluate_hypotheses(
                analysis=state.circuit_analysis,
                noise_config=state.noise_config,
                metrics=state.failure_metrics,
                interventions=interventions,
            )

        state.causal_graph = dag
        state.interventions = interventions
        state.hypotheses = hypotheses

        top_driver = interventions[0].factor_name if interventions else "none"
        top_eff = interventions[0].estimated_effect if interventions else 0.0
        state.log_decision(
            agent_name=self.name,
            action="causal_investigation",
            summary=(
                f"Constructed causal DAG and ran {len(interventions)} controlled do(...) interventions. "
                f"Top causal driver: {top_driver} (ATE on TV={top_eff:+.4f}). "
                f"Observational correlation summary kept separate ({len(corr_summary)} features)."
            ),
            payload={
                "num_interventions": len(interventions),
                "top_driver": top_driver,
                "top_ate": top_eff,
                "supported_hypotheses": [h.hypothesis_id for h in hypotheses if h.status == "SUPPORTED"],
                "observational_correlations": corr_summary,
            },
        )
        return state
