"""Agent 8: Error Mitigation Agent."""

from __future__ import annotations

from typing import Optional

from agents.base_agent import BaseAgent, SharedExperimentState
from mitigation.mitigation_manager import MitigationManager


class ErrorMitigationAgent(BaseAgent):
    name = "Agent 8: Error Mitigation Agent"

    def __init__(self, mitigation_manager: Optional[MitigationManager] = None) -> None:
        self.manager = mitigation_manager or MitigationManager()

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        evals = self.manager.evaluate_all_methods(
            spec=state.spec,
            noise_config=state.noise_config,
            shots=min(1024, state.shots),
            seed=state.seed + 700,
        )
        state.mitigation_evaluations = evals
        best = evals[0] if evals else None

        # Check potential disagreement with Optimization Agent if mitigation hurts instead of helping
        disagree = False
        disagree_note = ""
        if best and best.tv_reduction <= 0.0:
            disagree = True
            disagree_note = (
                "Mitigation yielded non-positive TV reduction under current noise profile; "
                "overhead may not be justified."
            )

        state.log_decision(
            agent_name=self.name,
            action="evaluate_error_mitigation",
            summary=(
                f"Evaluated {len(evals)} mitigation protocols. Best: "
                + (
                    f"{best.method_name} (TV reduction={best.tv_reduction:+.4f}, "
                    f"overhead=+{best.shots_overhead} shots, {best.time_overhead_ms:.1f}ms)."
                    if best
                    else "none."
                )
            ),
            payload={"evaluations": [e.to_dict() for e in evals]},
            disagreement_flag=disagree,
            disagreement_note=disagree_note,
        )
        return state
