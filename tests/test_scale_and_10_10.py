"""Tests for 30Q Clifford fast-path, QASM3/Backend adapter, partial correlations, moment-CCQRE & async runner."""

import time

from agents.async_runner import BackgroundPipelineRunner
from config.experiment_config import NoiseConfig, NoiseType
from core.backend_adapter import CirqLocalBackend, OptionalQiskitBackend, circuit_to_qasm3
from core.circuit_parser import build_bell_state, build_ghz_state, build_grover_search
from core.clifford_fastpath import (
    build_scalable_ghz_clifford,
    build_scalable_qec_repetition_clifford,
    run_clifford_fastpath,
)
from intelligence.causal_graph import CausalDependencyGraph
from intelligence.micro_causal import localize_moment_faults


def test_clifford_fastpath_scales_to_30_qubits():
    c30 = build_scalable_ghz_clifford(30)
    res_ideal = run_clifford_fastpath(c30, noise_config=None, shots=256, seed=42)
    assert res_ideal.num_qubits == 30
    assert res_ideal.success_probability == 1.0
    assert res_ideal.elapsed_ms < 5000.0

    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.005, measurement_prob=0.005)
    res_noisy = run_clifford_fastpath(c30, noise_config=noise, shots=256, seed=42)
    assert res_noisy.success_probability < 1.0

    qec_3block = build_scalable_qec_repetition_clifford(3)
    res_qec = run_clifford_fastpath(qec_3block, shots=128, seed=7, expected_outcomes={"11100" * 3})
    assert res_qec.num_qubits == 15
    assert res_qec.success_probability == 1.0


def test_qasm3_export_and_backend_adapters():
    bell = build_bell_state()
    qasm3 = circuit_to_qasm3(bell.circuit)
    assert "OPENQASM 3.0;" in qasm3
    assert "cx q[0], q[1];" in qasm3

    cirq_b = CirqLocalBackend()
    assert cirq_b.is_available()
    assert cirq_b.execute_ideal(bell.circuit, shots=256, seed=42).shots == 256

    qiskit_b = OptionalQiskitBackend()
    rep = qiskit_b.status_report()
    assert "available" in rep


def test_partial_correlation_and_moment_fault_localization():
    dag = CausalDependencyGraph()
    hist = [
        {"circuit_depth": 2, "gate_count": 2, "two_qubit_gate_count": 1, "noise_intensity": 0.01, "tv_distance": 0.02},
        {"circuit_depth": 4, "gate_count": 6, "two_qubit_gate_count": 2, "noise_intensity": 0.02, "tv_distance": 0.06},
        {"circuit_depth": 6, "gate_count": 10, "two_qubit_gate_count": 3, "noise_intensity": 0.05, "tv_distance": 0.16},
        {"circuit_depth": 8, "gate_count": 12, "two_qubit_gate_count": 4, "noise_intensity": 0.08, "tv_distance": 0.25},
        {"circuit_depth": 3, "gate_count": 4, "two_qubit_gate_count": 1, "noise_intensity": 0.10, "tv_distance": 0.22},
        {"circuit_depth": 10, "gate_count": 16, "two_qubit_gate_count": 5, "noise_intensity": 0.12, "tv_distance": 0.39},
    ]
    part = dag.compute_partial_correlations(hist)
    assert "noise_intensity" in part
    assert "CONFOUNDING_ADJUSTED_OBSERVATIONAL" in part["noise_intensity"]["evidence_type"]

    ghz = build_ghz_state(num_qubits=3)
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.06, measurement_prob=0.0)
    layers = localize_moment_faults(ghz, noise, shots=512, base_seed=42, num_seeds=3)
    assert len(layers) >= 2
    assert any(l["ate_tv"] < -0.01 for l in layers)


def test_async_background_pipeline_runner():
    runner = BackgroundPipelineRunner()
    bell = build_bell_state(redundant_pattern=True)
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.05, measurement_prob=0.04)
    jid = runner.submit(bell, noise, shots=512, seed=42, num_verification_seeds=3, persist=False)

    deadline = time.time() + 30.0
    st_obj = runner.get_status(jid)
    while st_obj is not None and st_obj.status == "RUNNING" and time.time() < deadline:
        time.sleep(0.25)
        st_obj = runner.get_status(jid)

    assert st_obj is not None
    assert st_obj.status == "COMPLETED"
    assert st_obj.result is not None
    assert len(st_obj.result.decisions) == 10
