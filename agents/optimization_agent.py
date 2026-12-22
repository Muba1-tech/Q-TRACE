"""Agent 7: Circuit Optimization Agent (proposes candidates only; never self-approves)."""

from __future__ import annotations

from typing import Optional

from agents.base_agent import BaseAgent, SharedExperimentState
from intelligence.optimization_engine import OptimizationEngine


class CircuitOptimizationAgent(BaseAgent):
    name = "Agent 7: Circuit Optimization Agent"

    def __init__(self, optimization_engine: Optional[OptimizationEngine] = None) -> None:
        self.engine = optimization_engine or OptimizationEngine()

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        candidates = self.engine.generate_and_rank_candidates(
            baseline_spec=state.spec,
            noise_config=state.noise_config,
            weights=state.objective_weights,
            shots=min(1024, state.shots),
            seed=state.seed + 500,
            include_mitigation=True,
        )
        state.repair_candidates = candidates
        top = candidates[0] if candidates else None
        state.log_decision(
            agent_name=self.name,
            action="propose_repair_candidates",
            summary=(
                f"Generated {len(candidates)} candidate repairs (pending independent verification). "
                + (
                    f"Top proposal: '{top.candidate_name}' (J={top.objective_score:.4f}, "
                    f"TV={top.metrics.tv_distance:.4f}, gates={top.analysis.gate_count})."
                    if top
                    else "No candidates generated."
                )
            ),
            payload={
                "proposed_top_strategy": top.strategy if top else None,
                "num_candidates": len(candidates),
                "Note": "Optimization agent cannot approve its own repairs.",
            },
        )
        return state
