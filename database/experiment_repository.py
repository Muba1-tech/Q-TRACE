"""Repository layer for saving and querying Q-TRACE experiments, interventions, repairs, and agent logs."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, func, select

from database.db_manager import DatabaseManager, get_db_manager
from database.models import (
    AgentDecisionRecord,
    ExperimentRecord,
    InterventionRecord,
    RepairCandidateRecord,
)


class ExperimentRepository:
    """Typed CRUD and analytics queries over the Q-TRACE SQLite store."""

    def __init__(self, db_manager: Optional[DatabaseManager] = None) -> None:
        self.db = db_manager or get_db_manager()

    def save_experiment(self, data: Dict[str, Any]) -> str:
        with self.db.session_scope() as session:
            existing = session.execute(
                select(ExperimentRecord).where(
                    ExperimentRecord.experiment_id == data["experiment_id"]
                )
            ).scalar_one_or_none()
            if existing is not None:
                return existing.experiment_id

            rec = ExperimentRecord(
                experiment_id=data["experiment_id"],
                parent_experiment_id=data.get("parent_experiment_id"),
                experiment_kind=data.get("experiment_kind", "baseline"),
                algorithm=data["algorithm"],
                circuit_name=data["circuit_name"],
                num_qubits=int(data["num_qubits"]),
                circuit_depth=int(data["circuit_depth"]),
                gate_count=int(data["gate_count"]),
                two_qubit_gate_count=int(data.get("two_qubit_gate_count", 0)),
                shots=int(data["shots"]),
                seed=int(data["seed"]),
                noise_type=data["noise_type"],
                noise_intensity=float(data.get("noise_intensity", 0.0)),
                noise_config_json=json.dumps(data.get("noise_config", {})),
                circuit_qasm=data["circuit_qasm"],
                ideal_counts_json=json.dumps(data.get("ideal_counts", {})),
                noisy_counts_json=json.dumps(data.get("noisy_counts", {})),
                metrics_json=json.dumps(data.get("metrics", {})),
                tv_distance=float(data.get("tv_distance", 0.0)),
                hellinger_distance=float(data.get("hellinger_distance", 0.0)),
                classical_fidelity=float(data.get("classical_fidelity", 1.0)),
                success_probability_ideal=float(data.get("success_probability_ideal", 0.0)),
                success_probability_noisy=float(data.get("success_probability_noisy", 0.0)),
                failure_severity=data.get("failure_severity", "NONE"),
                simulation_time_ms=float(data.get("simulation_time_ms", 0.0)),
                notes=data.get("notes", ""),
            )
            session.add(rec)
            return rec.experiment_id

    def save_interventions(self, experiment_id: str, items: List[Dict[str, Any]]) -> None:
        if not items:
            return
        with self.db.session_scope() as session:
            for item in items:
                session.add(
                    InterventionRecord(
                        experiment_id=experiment_id,
                        factor_name=str(item["factor_name"]),
                        baseline_value=str(item["baseline_value"]),
                        intervened_value=str(item["intervened_value"]),
                        outcome_metric=str(item["outcome_metric"]),
                        estimated_effect=float(item["estimated_effect"]),
                        ci_low=float(item["ci_low"]),
                        ci_high=float(item["ci_high"]),
                        p_value=float(item.get("p_value", 1.0)),
                        num_seeds=int(item.get("num_seeds", 1)),
                        details_json=json.dumps(item.get("details", {})),
                    )
                )

    def save_repairs(self, experiment_id: str, items: List[Dict[str, Any]]) -> None:
        if not items:
            return
        with self.db.session_scope() as session:
            for item in items:
                session.add(
                    RepairCandidateRecord(
                        experiment_id=experiment_id,
                        candidate_name=str(item["candidate_name"]),
                        strategy=str(item["strategy"]),
                        repaired_qasm=str(item["repaired_qasm"]),
                        objective_score=float(item["objective_score"]),
                        depth_before=int(item["depth_before"]),
                        depth_after=int(item["depth_after"]),
                        gates_before=int(item["gates_before"]),
                        gates_after=int(item["gates_after"]),
                        tv_before=float(item["tv_before"]),
                        tv_after=float(item["tv_after"]),
                        success_before=float(item["success_before"]),
                        success_after=float(item["success_after"]),
                        equivalence_passed=bool(item["equivalence_passed"]),
                        process_fidelity=float(item.get("process_fidelity", 0.0)),
                        verification_status=str(item["verification_status"]),
                        verification_details_json=json.dumps(item.get("verification_details", {})),
                    )
                )

    def save_agent_decisions(self, experiment_id: str, decisions: List[Dict[str, Any]]) -> None:
        if not decisions:
            return
        with self.db.session_scope() as session:
            for idx, d in enumerate(decisions, start=1):
                session.add(
                    AgentDecisionRecord(
                        experiment_id=experiment_id,
                        step_order=int(d.get("step_order", idx)),
                        agent_name=str(d["agent_name"]),
                        action=str(d["action"]),
                        decision_summary=str(d["decision_summary"]),
                        payload_json=json.dumps(d.get("payload", {})),
                        disagreement_flag=bool(d.get("disagreement_flag", False)),
                        disagreement_note=str(d.get("disagreement_note", "")),
                    )
                )

    def list_experiments(
        self,
        algorithm: Optional[str] = None,
        noise_type: Optional[str] = None,
        experiment_kind: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        with self.db.session_scope() as session:
            stmt = select(ExperimentRecord).order_by(desc(ExperimentRecord.created_at)).limit(limit)
            if algorithm and algorithm != "ALL":
                stmt = stmt.where(ExperimentRecord.algorithm == algorithm)
            if noise_type and noise_type != "ALL":
                stmt = stmt.where(ExperimentRecord.noise_type == noise_type)
            if experiment_kind and experiment_kind != "ALL":
                stmt = stmt.where(ExperimentRecord.experiment_kind == experiment_kind)
            rows = session.execute(stmt).scalars().all()
            return [self._exp_to_dict(r) for r in rows]

    def get_experiment_bundle(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        with self.db.session_scope() as session:
            exp = session.execute(
                select(ExperimentRecord).where(ExperimentRecord.experiment_id == experiment_id)
            ).scalar_one_or_none()
            if exp is None:
                return None

            interventions = session.execute(
                select(InterventionRecord).where(InterventionRecord.experiment_id == experiment_id)
            ).scalars().all()
            repairs = session.execute(
                select(RepairCandidateRecord).where(
                    RepairCandidateRecord.experiment_id == experiment_id
                )
            ).scalars().all()
            decisions = session.execute(
                select(AgentDecisionRecord)
                .where(AgentDecisionRecord.experiment_id == experiment_id)
                .order_by(AgentDecisionRecord.step_order)
            ).scalars().all()

            return {
                "experiment": self._exp_to_dict(exp),
                "interventions": [
                    {
                        "factor_name": i.factor_name,
                        "baseline_value": i.baseline_value,
                        "intervened_value": i.intervened_value,
                        "outcome_metric": i.outcome_metric,
                        "estimated_effect": i.estimated_effect,
                        "ci_low": i.ci_low,
                        "ci_high": i.ci_high,
                        "p_value": i.p_value,
                        "num_seeds": i.num_seeds,
                        "details": json.loads(i.details_json),
                    }
                    for i in interventions
                ],
                "repairs": [
                    {
                        "candidate_name": r.candidate_name,
                        "strategy": r.strategy,
                        "repaired_qasm": r.repaired_qasm,
                        "objective_score": r.objective_score,
                        "depth_before": r.depth_before,
                        "depth_after": r.depth_after,
                        "gates_before": r.gates_before,
                        "gates_after": r.gates_after,
                        "tv_before": r.tv_before,
                        "tv_after": r.tv_after,
                        "success_before": r.success_before,
                        "success_after": r.success_after,
                        "equivalence_passed": r.equivalence_passed,
                        "process_fidelity": r.process_fidelity,
                        "verification_status": r.verification_status,
                        "verification_details": json.loads(r.verification_details_json),
                    }
                    for r in repairs
                ],
                "agent_decisions": [
                    {
                        "step_order": d.step_order,
                        "agent_name": d.agent_name,
                        "action": d.action,
                        "decision_summary": d.decision_summary,
                        "payload": json.loads(d.payload_json),
                        "disagreement_flag": d.disagreement_flag,
                        "disagreement_note": d.disagreement_note,
                    }
                    for d in decisions
                ],
            }

    def get_dashboard_summary(self) -> Dict[str, Any]:
        with self.db.session_scope() as session:
            total_experiments = session.execute(
                select(func.count(ExperimentRecord.id))
            ).scalar_one()
            distinct_circuits = session.execute(
                select(func.count(func.distinct(ExperimentRecord.algorithm)))
            ).scalar_one()
            distinct_noise_models = session.execute(
                select(func.count(func.distinct(ExperimentRecord.noise_type)))
            ).scalar_one()
            failures_detected = session.execute(
                select(func.count(ExperimentRecord.id)).where(
                    ExperimentRecord.failure_severity.in_(["MODERATE", "HIGH", "CRITICAL"])
                )
            ).scalar_one()
            repairs_generated = session.execute(
                select(func.count(RepairCandidateRecord.id))
            ).scalar_one()
            improvements_verified = session.execute(
                select(func.count(RepairCandidateRecord.id)).where(
                    RepairCandidateRecord.verification_status.in_(
                        ["VERIFIED_IMPROVEMENT", "PARTIAL_IMPROVEMENT"]
                    )
                )
            ).scalar_one()
            avg_sim_ms = session.execute(
                select(func.avg(ExperimentRecord.simulation_time_ms))
            ).scalar_one()

            return {
                "total_experiments": int(total_experiments or 0),
                "circuits_tested": int(distinct_circuits or 0),
                "noise_models_tested": int(distinct_noise_models or 0),
                "failures_detected": int(failures_detected or 0),
                "repairs_generated": int(repairs_generated or 0),
                "improvements_verified": int(improvements_verified or 0),
                "avg_simulation_time_ms": float(avg_sim_ms or 0.0),
            }

    @staticmethod
    def _exp_to_dict(r: ExperimentRecord) -> Dict[str, Any]:
        return {
            "experiment_id": r.experiment_id,
            "parent_experiment_id": r.parent_experiment_id,
            "experiment_kind": r.experiment_kind,
            "created_at": r.created_at.isoformat() if r.created_at else "",
            "algorithm": r.algorithm,
            "circuit_name": r.circuit_name,
            "num_qubits": r.num_qubits,
            "circuit_depth": r.circuit_depth,
            "gate_count": r.gate_count,
            "two_qubit_gate_count": r.two_qubit_gate_count,
            "shots": r.shots,
            "seed": r.seed,
            "noise_type": r.noise_type,
            "noise_intensity": r.noise_intensity,
            "noise_config": json.loads(r.noise_config_json),
            "circuit_qasm": r.circuit_qasm,
            "ideal_counts": json.loads(r.ideal_counts_json),
            "noisy_counts": json.loads(r.noisy_counts_json),
            "metrics": json.loads(r.metrics_json),
            "tv_distance": r.tv_distance,
            "hellinger_distance": r.hellinger_distance,
            "classical_fidelity": r.classical_fidelity,
            "success_probability_ideal": r.success_probability_ideal,
            "success_probability_noisy": r.success_probability_noisy,
            "failure_severity": r.failure_severity,
            "simulation_time_ms": r.simulation_time_ms,
            "notes": r.notes,
        }
