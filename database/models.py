"""SQLAlchemy ORM models for persistent Q-TRACE experiment, causal, repair, and agent logs."""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ExperimentRecord(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_id = Column(String(64), unique=True, nullable=False, index=True)
    parent_experiment_id = Column(String(64), nullable=True, index=True)
    experiment_kind = Column(String(48), nullable=False, default="baseline", index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    algorithm = Column(String(64), nullable=False, index=True)
    circuit_name = Column(String(128), nullable=False)
    num_qubits = Column(Integer, nullable=False)
    circuit_depth = Column(Integer, nullable=False)
    gate_count = Column(Integer, nullable=False)
    two_qubit_gate_count = Column(Integer, nullable=False, default=0)

    shots = Column(Integer, nullable=False)
    seed = Column(Integer, nullable=False)
    noise_type = Column(String(48), nullable=False, index=True)
    noise_intensity = Column(Float, nullable=False, default=0.0)
    noise_config_json = Column(Text, nullable=False)

    circuit_qasm = Column(Text, nullable=False)
    ideal_counts_json = Column(Text, nullable=False)
    noisy_counts_json = Column(Text, nullable=False)
    metrics_json = Column(Text, nullable=False)

    tv_distance = Column(Float, nullable=False, default=0.0)
    hellinger_distance = Column(Float, nullable=False, default=0.0)
    classical_fidelity = Column(Float, nullable=False, default=1.0)
    success_probability_ideal = Column(Float, nullable=False, default=0.0)
    success_probability_noisy = Column(Float, nullable=False, default=0.0)
    failure_severity = Column(String(32), nullable=False, default="NONE")
    simulation_time_ms = Column(Float, nullable=False, default=0.0)
    notes = Column(Text, nullable=False, default="")

    interventions = relationship(
        "InterventionRecord", back_populates="experiment", cascade="all, delete-orphan"
    )
    repairs = relationship(
        "RepairCandidateRecord", back_populates="experiment", cascade="all, delete-orphan"
    )
    agent_decisions = relationship(
        "AgentDecisionRecord", back_populates="experiment", cascade="all, delete-orphan"
    )


class InterventionRecord(Base):
    __tablename__ = "interventions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_id = Column(
        String(64), ForeignKey("experiments.experiment_id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    factor_name = Column(String(64), nullable=False)
    baseline_value = Column(String(128), nullable=False)
    intervened_value = Column(String(128), nullable=False)
    outcome_metric = Column(String(64), nullable=False)
    estimated_effect = Column(Float, nullable=False)
    ci_low = Column(Float, nullable=False)
    ci_high = Column(Float, nullable=False)
    p_value = Column(Float, nullable=False, default=1.0)
    num_seeds = Column(Integer, nullable=False, default=1)
    details_json = Column(Text, nullable=False, default="{}")

    experiment = relationship("ExperimentRecord", back_populates="interventions")


class RepairCandidateRecord(Base):
    __tablename__ = "repair_candidates"

    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_id = Column(
        String(64), ForeignKey("experiments.experiment_id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    candidate_name = Column(String(128), nullable=False)
    strategy = Column(String(64), nullable=False)
    repaired_qasm = Column(Text, nullable=False)
    objective_score = Column(Float, nullable=False)

    depth_before = Column(Integer, nullable=False)
    depth_after = Column(Integer, nullable=False)
    gates_before = Column(Integer, nullable=False)
    gates_after = Column(Integer, nullable=False)

    tv_before = Column(Float, nullable=False)
    tv_after = Column(Float, nullable=False)
    success_before = Column(Float, nullable=False)
    success_after = Column(Float, nullable=False)

    equivalence_passed = Column(Boolean, nullable=False, default=False)
    process_fidelity = Column(Float, nullable=False, default=0.0)
    verification_status = Column(String(48), nullable=False, index=True)
    verification_details_json = Column(Text, nullable=False, default="{}")

    experiment = relationship("ExperimentRecord", back_populates="repairs")


class AgentDecisionRecord(Base):
    __tablename__ = "agent_decisions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_id = Column(
        String(64), ForeignKey("experiments.experiment_id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    step_order = Column(Integer, nullable=False)
    agent_name = Column(String(64), nullable=False)
    action = Column(String(128), nullable=False)
    decision_summary = Column(Text, nullable=False)
    payload_json = Column(Text, nullable=False, default="{}")
    disagreement_flag = Column(Boolean, nullable=False, default=False)
    disagreement_note = Column(Text, nullable=False, default="")

    experiment = relationship("ExperimentRecord", back_populates="agent_decisions")
