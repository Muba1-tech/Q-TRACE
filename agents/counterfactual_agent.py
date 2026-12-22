"""Agent 6: Counterfactual Experiment Agent."""

from __future__ import annotations

from typing import Optional

from agents.base_agent import BaseAgent, SharedExperimentState
from intelligence.counterfactual_engine import CounterfactualEngine
from mitigation.measurement_mitigation import apply_measurement_mitigation


class CounterfactualExperimentAgent(BaseAgent):
    name = "Agent 6: Counterfactual Experiment Agent"

    def __init__(self, counterfactual_engine: Optional[CounterfactualEngine] = None) -> None:
        self.engine = counterfactual_engine or CounterfactualEngine()

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        outcomes = []
        shots_cf = min(1024, state.shots)
        n_seeds = min(4, state.num_verification_seeds)

        # CF-1: What if all noise were reduced by 50%?
        if state.noise_config.effective_intensity() > 0.0:
            cf1 = self.engine.run_noise_reduction_counterfactual(
                spec=state.spec,
                baseline_noise=state.noise_config,
                target_parameter="all_noise",
                reduction_fraction=0.5,
                shots=shots_cf,
                seed=state.seed + 300,
                num_seeds=n_seeds,
            )
            outcomes.append(cf1)

        # CF-2: What if readout measurement mitigation were applied?
        if state.noise_config.measurement_error_prob > 0.0 or state.noise_config.effective_intensity() > 0.0:
            def _mit_fn(counts, s):
                return apply_measurement_mitigation(
                    state.spec.circuit,
                    counts,
                    noise_config=state.noise_config,
                    simulator=self.engine.simulator,
                    calibration_shots=min(512, shots_cf),
                    seed=s,
                ).mitigated_probabilities

            cf2 = self.engine.run_mitigation_counterfactual(
                spec=state.spec,
                noise_config=state.noise_config,
                mitigate_fn=_mit_fn,
                mitigation_label="readout_error_mitigation",
                shots=shots_cf,
                seed=state.seed + 400,
                num_seeds=n_seeds,
            )
            outcomes.append(cf2)

        state.counterfactuals = outcomes
        summary_bits = [f"{o.intervention_type}: dTV={o.measured_tv_change:+.4f}" for o in outcomes]
        state.log_decision(
            agent_name=self.name,
            action="run_counterfactuals",
            summary=f"Executed {len(outcomes)} counterfactual world experiments: [{'; '.join(summary_bits)}].",
            payload={"counterfactuals": [o.to_dict() for o in outcomes]},
        )
        return state
