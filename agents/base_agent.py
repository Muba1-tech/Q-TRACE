"""Shared agent state, structured message logging, and deterministic base agent contract."""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from config.experiment_config import NoiseConfig, ObjectiveWeights
from core.circuit_analyzer import CircuitAnalysis
from core.circuit_parser import CircuitSpec, circuit_to_qasm2
from core.metrics import DistributionMetrics
from core.quantum_simulator import SimulationResult
from intelligence.causal_graph import CausalDependencyGraph
from intelligence.counterfactual_engine import CounterfactualOutcome
from intelligence.hypothesis_manager import CausalHypothesis
from intelligence.intervention_engine import InterventionResult
from intelligence.optimization_engine import RepairCandidate
from mitigation.mitigation_manager import MitigationEvaluation
from verification.verification_engine import VerificationReport


logger = logging.getLogger("qtrace.agents")


@dataclass
class AgentDecision:
    step_order: int
    agent_name: str
    action: str
    decision_summary: str
    payload: Dict[str, Any] = field(default_factory=dict)
    disagreement_flag: bool = False
    disagreement_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_order": self.step_order,
            "agent_name": self.agent_name,
            "action": self.action,
            "decision_summary": self.decision_summary,
            "payload": self.payload,
            "disagreement_flag": self.disagreement_flag,
            "disagreement_note": self.disagreement_note,
        }


@dataclass
class SharedExperimentState:
    """Typed blackboard state passed deterministically across the 10-agent pipeline."""

    experiment_id: str
    spec: CircuitSpec
    noise_config: NoiseConfig
    shots: int = 2048
    seed: int = 42
    objective_weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    num_verification_seeds: int = 5

    # Agent outputs
    circuit_analysis: Optional[CircuitAnalysis] = None
    noise_plan: Dict[str, Any] = field(default_factory=dict)
    ideal_result: Optional[SimulationResult] = None
    noisy_result: Optional[SimulationResult] = None
    failure_metrics: Optional[DistributionMetrics] = None
    causal_graph: Optional[CausalDependencyGraph] = None
    interventions: List[InterventionResult] = field(default_factory=list)
    hypotheses: List[CausalHypothesis] = field(default_factory=list)
    counterfactuals: List[CounterfactualOutcome] = field(default_factory=list)
    repair_candidates: List[RepairCandidate] = field(default_factory=list)
    mitigation_evaluations: List[MitigationEvaluation] = field(default_factory=list)
    verification_reports: Dict[str, VerificationReport] = field(default_factory=dict)
    selected_verified_repair: Optional[RepairCandidate] = None
    research_summary: Dict[str, Any] = field(default_factory=dict)

    # Deduplication, audit trail, and fault tolerance
    seen_fingerprints: Set[str] = field(default_factory=set)
    decisions: List[AgentDecision] = field(default_factory=list)
    recovery_events: List[str] = field(default_factory=list)

    def fingerprint(self) -> str:
        payload = {
            "qasm": circuit_to_qasm2(self.spec.circuit),
            "noise": self.noise_config.to_dict(),
            "shots": self.shots,
            "seed": self.seed,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def log_decision(
        self,
        agent_name: str,
        action: str,
        summary: str,
        payload: Optional[Dict[str, Any]] = None,
        disagreement_flag: bool = False,
        disagreement_note: str = "",
    ) -> None:
        step = len(self.decisions) + 1
        decision = AgentDecision(
            step_order=step,
            agent_name=agent_name,
            action=action,
            decision_summary=summary,
            payload=payload or {},
            disagreement_flag=disagreement_flag,
            disagreement_note=disagreement_note,
        )
        self.decisions.append(decision)
        logger.info("[%s] %s: %s", agent_name, action, summary)


class BaseAgent(ABC):
    """Abstract deterministic agent operating on SharedExperimentState."""

    name: str = "BaseAgent"

    @abstractmethod
    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        """Execute this agent's single responsibility on the shared state."""
