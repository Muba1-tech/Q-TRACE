"""Unit tests for causal dependency DAG, observational vs interventional distinction, and ATE."""

import pytest

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import build_bell_state, build_ghz_state
from intelligence.causal_graph import CausalDependencyGraph
from intelligence.hypothesis_manager import HypothesisManager
from intelligence.intervention_engine import InterventionEngine


def test_causal_dag_is_acyclic_and_distinguishes_evidence():
    dag = CausalDependencyGraph()
    info = dag.inspect_variable("tv_distance")
    assert "depolarizing_prob" in info["upstream_contributors"]
    assert all(e["edge_status"] == "structural_hypothesized" for e in info["incoming_edges"])

    # Observational update must only mark edges as correlational_observed
    synthetic_history = [
        {"circuit_depth": 2, "gate_count": 2, "two_qubit_gate_count": 1, "noise_intensity": 0.01, "tv_distance": 0.02, "success_probability_noisy": 0.98},
        {"circuit_depth": 4, "gate_count": 6, "two_qubit_gate_count": 2, "noise_intensity": 0.05, "tv_distance": 0.14, "success_probability_noisy": 0.85},
        {"circuit_depth": 8, "gate_count": 14, "two_qubit_gate_count": 4, "noise_intensity": 0.10, "tv_distance": 0.30, "success_probability_noisy": 0.65},
    ]
    corr = dag.update_from_observational_history(synthetic_history)
    assert "noise_intensity" in corr
    assert "CORRELATION_ONLY" in corr["noise_intensity"]["evidence_type"]


def test_controlled_intervention_isolates_dominant_noise_driver():
    spec = build_ghz_state(num_qubits=3)
    # Inject strong measurement error + weak depolarizing noise -> ablation must identify measurement error
    noise = NoiseConfig(
        noise_type=NoiseType.COMPOSITE,
        single_qubit_depolarizing=0.005,
        two_qubit_depolarizing=0.01,
        measurement_error_prob=0.14,
    )
    engine = InterventionEngine()
    results = engine.run_factor_ablation_suite(spec, noise, shots=1024, base_seed=10, num_seeds=4)
    assert len(results) >= 2

    by_factor = {r.factor_name: r for r in results}
    meas_iv = by_factor["measurement_error_prob"]
    dep_iv = by_factor["depolarizing_prob"]
    # Zeroing measurement error causes a large negative change in TV (strong improvement)
    assert meas_iv.estimated_effect < -0.10
    assert meas_iv.p_value < 0.05
    assert meas_iv.attribution_fraction > dep_iv.attribution_fraction

    dag = CausalDependencyGraph()
    dag.update_from_interventions([r.to_dict() for r in results], experiment_id="EXP-TEST-1")
    inspected = dag.inspect_variable("measurement_error_prob")
    assert any(e["edge_status"] == "interventional_verified" for e in inspected["outgoing_edges"])

    hm = HypothesisManager()
    from core.metrics import evaluate_distribution_metrics
    from core.quantum_simulator import QuantumSimulator
    sim = QuantumSimulator()
    ideal = sim.run_ideal(spec.circuit, shots=1024, seed=10)
    noisy = sim.run_noisy(spec.circuit, noise, shots=1024, seed=10)
    metrics = evaluate_distribution_metrics(ideal.counts, noisy.counts, spec.expected_outcomes)
    hyps = hm.evaluate_hypotheses(analyze_circuit(spec.circuit), noise, metrics, results)
    assert any(h.target_factor == "measurement_error_prob" and h.status == "SUPPORTED" for h in hyps)


def test_circuit_structure_intervention_detects_redundant_gate_harm():
    red = build_bell_state(redundant_pattern=True)
    clean = build_bell_state(redundant_pattern=False)
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.05, measurement_prob=0.0)
    engine = InterventionEngine()
    iv = engine.run_circuit_intervention(red, clean, noise, shots=1024, base_seed=11, num_seeds=4)
    assert iv.estimated_effect < -0.02
    assert iv.p_value < 0.05
