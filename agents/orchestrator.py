"""Multi-agent Q-TRACE Orchestrator coordinating all 10 deterministic research agents."""

from __future__ import annotations

import logging
import uuid
from typing import Callable, Optional

from agents.base_agent import SharedExperimentState
from agents.causal_agent import CausalIntelligenceAgent
from agents.circuit_agent import QuantumCircuitAnalystAgent
from agents.counterfactual_agent import CounterfactualExperimentAgent
from agents.failure_agent import FailureDetectionAgent
from agents.mitigation_agent import ErrorMitigationAgent
from agents.noise_agent import NoiseIntelligenceAgent
from agents.optimization_agent import CircuitOptimizationAgent
from agents.research_agent import ResearchIntelligenceAgent
from agents.simulation_agent import QuantumSimulationAgent
from agents.verification_agent import ScientificVerificationAgent
from config.experiment_config import NoiseConfig, ObjectiveWeights
from core.circuit_parser import CircuitSpec, circuit_to_qasm2
from core.quantum_simulator import QuantumSimulator
from database.experiment_repository import ExperimentRepository


logger = logging.getLogger("qtrace.orchestrator")


class QTraceOrchestrator:
    """Runs the complete 10-agent CCQRE pipeline with fault recovery and DB persistence."""

    def __init__(
        self,
        simulator: Optional[QuantumSimulator] = None,
        repository: Optional[ExperimentRepository] = None,
    ) -> None:
        self.simulator = simulator or QuantumSimulator()
        self.repository = repository or ExperimentRepository()

        self.circuit_agent = QuantumCircuitAnalystAgent()
        self.noise_agent = NoiseIntelligenceAgent()
        self.simulation_agent = QuantumSimulationAgent(self.simulator)
        self.failure_agent = FailureDetectionAgent()
        self.causal_agent = CausalIntelligenceAgent()
        self.counterfactual_agent = CounterfactualExperimentAgent()
        self.optimization_agent = CircuitOptimizationAgent()
        self.mitigation_agent = ErrorMitigationAgent()
        self.verification_agent = ScientificVerificationAgent()
        self.research_agent = ResearchIntelligenceAgent()

    def run_full_pipeline(
        self,
        spec: CircuitSpec,
        noise_config: NoiseConfig,
        shots: int = 2048,
        seed: int = 42,
        objective_weights: Optional[ObjectiveWeights] = None,
        num_verification_seeds: int = 4,
        persist: bool = True,
        experiment_kind: str = "ccqre_pipeline",
        notes: str = "",
        on_step_progress: Optional[Callable[[int, int, str], None]] = None,
    ) -> SharedExperimentState:
        exp_id = f"EXP-{uuid.uuid4().hex[:10].upper()}"
        state = SharedExperimentState(
            experiment_id=exp_id,
            spec=spec,
            noise_config=noise_config,
            shots=shots,
            seed=seed,
            objective_weights=objective_weights or ObjectiveWeights(),
            num_verification_seeds=num_verification_seeds,
        )

        def _notify(step: int, label: str) -> None:
            if on_step_progress is not None:
                on_step_progress(step, 10, label)

        # Critical stages (1-4)
        _notify(1, self.circuit_agent.name)
        state = self.circuit_agent.run(state)
        _notify(2, self.noise_agent.name)
        state = self.noise_agent.run(state)
        _notify(3, self.simulation_agent.name)
        state = self.simulation_agent.run(state)
        _notify(4, self.failure_agent.name)
        state = self.failure_agent.run(state)

        # Stage 5: Causal intelligence (with observational history context)
        _notify(5, self.causal_agent.name)
        try:
            history = self.repository.list_experiments(limit=100) if persist else []
            state = self.causal_agent.run(state, historical_experiments=history)
        except Exception as exc:
            msg = f"CausalIntelligenceAgent recovered from error: {exc}"
            state.recovery_events.append(msg)
            logger.warning(msg)

        # Stage 6: Counterfactual experiments
        _notify(6, self.counterfactual_agent.name)
        try:
            state = self.counterfactual_agent.run(state)
        except Exception as exc:
            msg = f"CounterfactualExperimentAgent recovered from error: {exc}"
            state.recovery_events.append(msg)
            logger.warning(msg)

        # Stage 7: Candidate repair generation (proposal only)
        _notify(7, self.optimization_agent.name)
        state = self.optimization_agent.run(state)

        # Stage 8: Error mitigation benchmarking
        _notify(8, self.mitigation_agent.name)
        try:
            state = self.mitigation_agent.run(state)
        except Exception as exc:
            msg = f"ErrorMitigationAgent recovered from error: {exc}"
            state.recovery_events.append(msg)
            logger.warning(msg)

        # Stage 9: Independent Scientific Verification
        _notify(9, self.verification_agent.name)
        state = self.verification_agent.run(state)

        # Stage 10: Research Evidence Synthesis
        _notify(10, self.research_agent.name)
        state = self.research_agent.run(state)

        if persist:
            self._persist_state(state, experiment_kind=experiment_kind, notes=notes)

        return state

    def _persist_state(
        self, state: SharedExperimentState, experiment_kind: str, notes: str
    ) -> None:
        analysis = state.circuit_analysis
        metrics = state.failure_metrics
        ideal = state.ideal_result
        noisy = state.noisy_result
        if analysis is None or metrics is None or ideal is None or noisy is None:
            return

        self.repository.save_experiment(
            {
                "experiment_id": state.experiment_id,
                "experiment_kind": experiment_kind,
                "algorithm": state.spec.algorithm,
                "circuit_name": state.spec.name,
                "num_qubits": analysis.num_qubits,
                "circuit_depth": analysis.circuit_depth,
                "gate_count": analysis.gate_count,
                "two_qubit_gate_count": analysis.two_qubit_gate_count,
                "shots": state.shots,
                "seed": state.seed,
                "noise_type": state.noise_config.noise_type.value,
                "noise_intensity": state.noise_config.effective_intensity(),
                "noise_config": state.noise_config.to_dict(),
                "circuit_qasm": circuit_to_qasm2(state.spec.circuit),
                "ideal_counts": ideal.counts,
                "noisy_counts": noisy.counts,
                "metrics": metrics.to_dict(),
                "tv_distance": metrics.tv_distance,
                "hellinger_distance": metrics.hellinger_distance,
                "classical_fidelity": metrics.classical_fidelity,
                "success_probability_ideal": metrics.success_probability_ideal,
                "success_probability_noisy": metrics.success_probability_noisy,
                "failure_severity": metrics.failure_severity,
                "simulation_time_ms": ideal.elapsed_ms + noisy.elapsed_ms,
                "notes": notes,
            }
        )

        self.repository.save_interventions(
            state.experiment_id, [iv.to_dict() for iv in state.interventions]
        )

        repair_rows = []
        for cand in state.repair_candidates:
            rep = state.verification_reports.get(cand.strategy)
            repair_rows.append(
                {
                    "candidate_name": cand.candidate_name,
                    "strategy": cand.strategy,
                    "repaired_qasm": circuit_to_qasm2(cand.spec.circuit),
                    "objective_score": cand.objective_score,
                    "depth_before": analysis.circuit_depth,
                    "depth_after": cand.analysis.circuit_depth,
                    "gates_before": analysis.gate_count,
                    "gates_after": cand.analysis.gate_count,
                    "tv_before": metrics.tv_distance,
                    "tv_after": cand.metrics.tv_distance,
                    "success_before": metrics.success_probability_noisy,
                    "success_after": cand.metrics.success_probability_noisy,
                    "equivalence_passed": cand.equivalence_passed,
                    "process_fidelity": cand.process_fidelity,
                    "verification_status": rep.status if rep else "INSUFFICIENT_EVIDENCE",
                    "verification_details": rep.to_dict() if rep else {},
                }
            )
        self.repository.save_repairs(state.experiment_id, repair_rows)
        self.repository.save_agent_decisions(
            state.experiment_id, [d.to_dict() for d in state.decisions]
        )
