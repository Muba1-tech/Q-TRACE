"""Agent 1: Quantum Circuit Analyst."""

from __future__ import annotations

from agents.base_agent import BaseAgent, SharedExperimentState
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import validate_circuit


class QuantumCircuitAnalystAgent(BaseAgent):
    name = "Agent 1: Quantum Circuit Analyst"

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        validate_circuit(state.spec.circuit)
        analysis = analyze_circuit(state.spec.circuit)
        state.circuit_analysis = analysis
        state.log_decision(
            agent_name=self.name,
            action="analyze_circuit",
            summary=(
                f"Analyzed {state.spec.name}: {analysis.num_qubits}Q, depth={analysis.circuit_depth}, "
                f"gates={analysis.gate_count} (2Q={analysis.two_qubit_gate_count}), "
                f"{len(analysis.optimization_opportunities)} optimization hint(s)."
            ),
            payload={
                "num_qubits": analysis.num_qubits,
                "circuit_depth": analysis.circuit_depth,
                "gate_count": analysis.gate_count,
                "two_qubit_gate_count": analysis.two_qubit_gate_count,
                "entangling_ratio": analysis.entangling_ratio,
                "opportunities": analysis.optimization_opportunities,
            },
        )
        return state
