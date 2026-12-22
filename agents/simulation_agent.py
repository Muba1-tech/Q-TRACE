"""Agent 3: Quantum Simulation Agent."""

from __future__ import annotations

from typing import Optional

from agents.base_agent import BaseAgent, SharedExperimentState
from core.quantum_simulator import QuantumSimulator


class QuantumSimulationAgent(BaseAgent):
    name = "Agent 3: Quantum Simulation Agent"

    def __init__(self, simulator: Optional[QuantumSimulator] = None) -> None:
        self.simulator = simulator or QuantumSimulator()

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        ideal_res = self.simulator.run_ideal(
            state.spec.circuit, shots=state.shots, seed=state.seed
        )
        noisy_res = self.simulator.run_noisy(
            state.spec.circuit,
            noise_config=state.noise_config,
            shots=state.shots,
            seed=state.seed,
        )
        state.ideal_result = ideal_res
        state.noisy_result = noisy_res
        state.log_decision(
            agent_name=self.name,
            action="execute_simulations",
            summary=(
                f"Executed ideal ({ideal_res.elapsed_ms:.1f}ms) and noisy "
                f"{state.noise_config.noise_type.value} ({noisy_res.elapsed_ms:.1f}ms) simulations "
                f"for {state.shots} shots (seed={state.seed})."
            ),
            payload={
                "ideal_backend": ideal_res.backend_name,
                "noisy_backend": noisy_res.backend_name,
                "ideal_ms": ideal_res.elapsed_ms,
                "noisy_ms": noisy_res.elapsed_ms,
                "unique_ideal_outcomes": len(ideal_res.counts),
                "unique_noisy_outcomes": len(noisy_res.counts),
            },
        )
        return state
