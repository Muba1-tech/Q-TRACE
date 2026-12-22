"""Agent 4: Failure Detection Agent."""

from __future__ import annotations

from agents.base_agent import BaseAgent, SharedExperimentState
from core.metrics import evaluate_distribution_metrics


class FailureDetectionAgent(BaseAgent):
    name = "Agent 4: Failure Detection Agent"

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        if state.ideal_result is None or state.noisy_result is None:
            raise RuntimeError("Simulation results missing before Failure Detection.")

        metrics = evaluate_distribution_metrics(
            ideal_counts=state.ideal_result.counts,
            noisy_counts=state.noisy_result.counts,
            expected_outcomes=state.spec.expected_outcomes or None,
            success_predicate=state.spec.get_success_predicate(),
        )
        state.failure_metrics = metrics
        state.log_decision(
            agent_name=self.name,
            action="detect_degradation",
            summary=(
                f"Severity={metrics.failure_severity}: TV={metrics.tv_distance:.4f}, "
                f"Hellinger={metrics.hellinger_distance:.4f}, "
                f"Success={metrics.success_probability_ideal:.3f}->{metrics.success_probability_noisy:.3f}."
            ),
            payload=metrics.to_dict(),
        )
        return state
