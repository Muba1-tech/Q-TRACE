"""Unit tests for QPU Digital Twin, Pauli Observables, Micro-CCQRE, DD, Twirling & Sparse REM."""

import cirq
import pytest

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import (
    build_bell_state,
    build_ghz_state,
    build_qaoa_maxcut,
    build_qec_repetition_code,
)
from core.hardware_twin import (
    get_qpu_profile,
    inject_hardware_noise,
    route_circuit_to_topology,
)
from core.metrics import evaluate_distribution_metrics
from core.observables import evaluate_pauli_observable
from core.quantum_simulator import QuantumSimulator
from intelligence.micro_causal import localize_gate_faults
from mitigation.dynamical_decoupling import apply_dynamical_decoupling
from mitigation.pauli_twirling import generate_pauli_twirled_circuit, run_pauli_twirling
from mitigation.sparse_readout import apply_sparse_readout_mitigation
from verification.equivalence_checker import EquivalenceChecker
from visualization.circuit_visualizer import plot_causal_circuit_heatmap_plotly


def test_qec_and_qaoa_circuits_ideal_and_pennylane():
    sim = QuantumSimulator()
    qec = build_qec_repetition_code()
    res_qec = sim.run_ideal(qec.circuit, shots=1024, seed=42)
    assert res_qec.probabilities.get("11100", 0.0) == pytest.approx(1.0)
    pl_qec = sim.cross_check_pennylane_ideal(qec.circuit)
    assert pl_qec.get("11100", 0.0) == pytest.approx(1.0, abs=1e-6)

    qaoa = build_qaoa_maxcut()
    res_qaoa = sim.run_ideal(qaoa.circuit, shots=1024, seed=42)
    succ = sum(v for k, v in res_qaoa.probabilities.items() if k in qaoa.expected_outcomes)
    assert succ > 0.70


def test_hardware_twin_routing_and_heterogeneous_noise():
    ghz = build_ghz_state(num_qubits=3)
    profile = get_qpu_profile("ibm_5q_heavy_hex_slice")
    routed, stats = route_circuit_to_topology(ghz.circuit, profile)
    assert stats["routed_gate_count"] >= 3
    noisy_hw = inject_hardware_noise(routed, profile, include_coherent_drift=True)
    sim = cirq.DensityMatrixSimulator(seed=42)
    res = sim.run(noisy_hw, repetitions=1024)
    assert res.measurements["m"].shape == (1024, 3)


def test_pauli_observables_detect_phase_errors():
    bell = build_bell_state()
    phase_noise = NoiseConfig.from_preset(NoiseType.PHASE_FLIP, strength=0.15, measurement_prob=0.0)
    ev = evaluate_pauli_observable(bell.circuit, phase_noise, observable_preset="stabilizer_xx_zz", shots=1024, seed=42)
    assert ev.ideal_energy == pytest.approx(1.0, abs=0.05)
    assert ev.noisy_energy < 0.80
    assert ev.abs_error > 0.20


def test_micro_ccqre_gate_localization_and_heatmap():
    ghz = build_ghz_state(num_qubits=3)
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.08, measurement_prob=0.0)
    attrs, q_scores = localize_gate_faults(ghz, noise, shots=1024, base_seed=12, num_seeds=3)
    assert len(attrs) == 3
    assert any(a.ate_tv < -0.02 for a in attrs)
    fig = plot_causal_circuit_heatmap_plotly(ghz.circuit, [a.to_dict() for a in attrs])
    assert len(fig.data) >= 3


def test_dynamical_decoupling_pauli_twirling_and_sparse_readout():
    ghz = build_ghz_state(num_qubits=3)
    eq = EquivalenceChecker()

    dd_cpmg = apply_dynamical_decoupling(ghz.circuit, sequence="cpmg")
    dd_xy4 = apply_dynamical_decoupling(ghz.circuit, sequence="xy4")
    assert eq.verify(ghz.circuit, dd_cpmg).passed
    assert eq.verify(ghz.circuit, dd_xy4).passed

    twirled = generate_pauli_twirled_circuit(ghz.circuit, seed=99)
    assert eq.verify(ghz.circuit, twirled).passed

    sim = QuantumSimulator()
    ro_noise = NoiseConfig.from_preset(NoiseType.MEASUREMENT, strength=0.12, measurement_prob=0.12)
    ideal = sim.run_ideal(ghz.circuit, shots=1024, seed=42)
    noisy = sim.run_noisy(ghz.circuit, ro_noise, shots=1024, seed=42)
    m_base = evaluate_distribution_metrics(ideal.counts, noisy.counts, ghz.expected_outcomes)
    sp = apply_sparse_readout_mitigation(ghz.circuit, noisy.counts, ro_noise, simulator=sim, calibration_shots=1024, seed=42)
    m_sp = evaluate_distribution_metrics(ideal.counts, sp.mitigated_probabilities, ghz.expected_outcomes)
    assert m_sp.tv_distance < m_base.tv_distance
    assert sp.subspace_size > 0

    tw_res = run_pauli_twirling(ghz.circuit, ro_noise, simulator=sim, num_twirls=4, shots=512, seed=42)
    assert len(tw_res.mitigated_probabilities) > 0
