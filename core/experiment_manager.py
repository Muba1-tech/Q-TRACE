"""End-to-end baseline experiment execution and persistence helper."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

from config.experiment_config import NoiseConfig, SupportedAlgorithm
from core.circuit_analyzer import CircuitAnalysis, analyze_circuit
from core.circuit_parser import (
    CircuitSpec,
    build_example_circuit,
    circuit_to_qasm2,
)
from core.metrics import DistributionMetrics, evaluate_distribution_metrics
from core.quantum_simulator import QuantumSimulator, SimulationResult
from database.experiment_repository import ExperimentRepository


@dataclass
class ExecutedExperiment:
    experiment_id: str
    spec: CircuitSpec
    analysis: CircuitAnalysis
    noise_config: NoiseConfig
    ideal_result: SimulationResult
    noisy_result: SimulationResult
    metrics: DistributionMetrics

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "algorithm": self.spec.algorithm,
            "circuit_name": self.spec.name,
            "num_qubits": self.analysis.num_qubits,
            "circuit_depth": self.analysis.circuit_depth,
            "gate_count": self.analysis.gate_count,
            "two_qubit_gate_count": self.analysis.two_qubit_gate_count,
            "shots": self.noisy_result.shots,
            "seed": self.noisy_result.seed,
            "noise_type": self.noise_config.noise_type.value,
            "noise_intensity": self.noise_config.effective_intensity(),
            "metrics": self.metrics.to_dict(),
            "simulation_time_ms": self.ideal_result.elapsed_ms + self.noisy_result.elapsed_ms,
        }


class ExperimentManager:
    """Coordinates simulation, analysis, metric evaluation, and DB persistence."""

    def __init__(
        self,
        simulator: Optional[QuantumSimulator] = None,
        repository: Optional[ExperimentRepository] = None,
    ) -> None:
        self.simulator = simulator or QuantumSimulator()
        self.repository = repository or ExperimentRepository()

    @staticmethod
    def new_experiment_id(prefix: str = "EXP") -> str:
        return f"{prefix}-{uuid.uuid4().hex[:10].upper()}"

    def run_baseline_experiment(
        self,
        spec: CircuitSpec,
        noise_config: NoiseConfig,
        shots: int = 2048,
        seed: int = 42,
        experiment_kind: str = "baseline",
        parent_experiment_id: Optional[str] = None,
        notes: str = "",
        persist: bool = True,
    ) -> ExecutedExperiment:
        analysis = analyze_circuit(spec.circuit)
        ideal_res = self.simulator.run_ideal(spec.circuit, shots=shots, seed=seed)
        noisy_res = self.simulator.run_noisy(
            spec.circuit, noise_config=noise_config, shots=shots, seed=seed
        )
        metrics = evaluate_distribution_metrics(
            ideal_counts=ideal_res.counts,
            noisy_counts=noisy_res.counts,
            expected_outcomes=spec.expected_outcomes or None,
            success_predicate=spec.get_success_predicate(),
        )
        exp_id = self.new_experiment_id("EXP")
        if persist:
            self.repository.save_experiment(
                {
                    "experiment_id": exp_id,
                    "parent_experiment_id": parent_experiment_id,
                    "experiment_kind": experiment_kind,
                    "algorithm": spec.algorithm,
                    "circuit_name": spec.name,
                    "num_qubits": analysis.num_qubits,
                    "circuit_depth": analysis.circuit_depth,
                    "gate_count": analysis.gate_count,
                    "two_qubit_gate_count": analysis.two_qubit_gate_count,
                    "shots": shots,
                    "seed": seed,
                    "noise_type": noise_config.noise_type.value,
                    "noise_intensity": noise_config.effective_intensity(),
                    "noise_config": noise_config.to_dict(),
                    "circuit_qasm": circuit_to_qasm2(spec.circuit),
                    "ideal_counts": ideal_res.counts,
                    "noisy_counts": noisy_res.counts,
                    "metrics": metrics.to_dict(),
                    "tv_distance": metrics.tv_distance,
                    "hellinger_distance": metrics.hellinger_distance,
                    "classical_fidelity": metrics.classical_fidelity,
                    "success_probability_ideal": metrics.success_probability_ideal,
                    "success_probability_noisy": metrics.success_probability_noisy,
                    "failure_severity": metrics.failure_severity,
                    "simulation_time_ms": ideal_res.elapsed_ms + noisy_res.elapsed_ms,
                    "notes": notes,
                }
            )
        return ExecutedExperiment(
            experiment_id=exp_id,
            spec=spec,
            analysis=analysis,
            noise_config=noise_config,
            ideal_result=ideal_res,
            noisy_result=noisy_res,
            metrics=metrics,
        )

    def run_algorithm_preset(
        self,
        algorithm: SupportedAlgorithm | str,
        noise_config: NoiseConfig,
        num_qubits: int = 3,
        shots: int = 2048,
        seed: int = 42,
        redundant_pattern: bool = False,
        persist: bool = True,
    ) -> ExecutedExperiment:
        spec = build_example_circuit(
            algorithm=algorithm,
            num_qubits=num_qubits,
            redundant_pattern=redundant_pattern,
        )
        return self.run_baseline_experiment(
            spec=spec,
            noise_config=noise_config,
            shots=shots,
            seed=seed,
            persist=persist,
        )
