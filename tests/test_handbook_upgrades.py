"""Unit tests for Handbook Upgrades: NumPy Engines, Bloch, Algorithms, QRNG, BB84, Superdense, QML, ZNE."""

import cirq
import numpy as np
import pytest

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import (
    build_bell_state,
    build_bernstein_vazirani,
    build_ghz_state,
    build_grover_sudoku,
    build_quantum_half_adder,
    build_superdense_coding,
    strip_measurements,
)
from core.custom_statevector_engine import (
    KroneckerEngine,
    SimpleQuantumCircuit,
    TensorEngine,
    benchmark_kronecker_vs_tensor,
    cirq_to_simple_circuit,
)
from core.protocols import (
    run_bb84_session,
    run_qrng_benchmark,
    run_superdense_messenger,
)
from core.qml_bench import run_quantum_kernel_reliability_benchmark
from core.quantum_simulator import QuantumSimulator
from mitigation.zero_noise_extrapolation import (
    fold_global,
    fold_local_2q,
    plot_zne_decay_curve_plotly,
    run_zne_decay_analysis,
)
from verification.equivalence_checker import EquivalenceChecker
from visualization.bloch_visualizer import (
    compute_bloch_vectors_for_circuit,
    plot_bloch_sphere_plotly,
)


def test_custom_numpy_engines_match_cirq_exactly():
    sc = SimpleQuantumCircuit(4)
    sc.h(0).cx(0, 1).ry(0.7, 2).cp(1.1, 1, 2).ccx(0, 1, 3).rz(-0.4, 3)

    psi_k = KroneckerEngine().simulate(sc)
    psi_t = TensorEngine().simulate(sc)
    fid_kt = float(abs(np.vdot(psi_k, psi_t)) ** 2)
    assert fid_kt == pytest.approx(1.0, abs=1e-12)

    # Cross-check against Cirq on GHZ 4Q
    ghz4 = build_ghz_state(num_qubits=4)
    body = strip_measurements(ghz4.circuit)
    qs = sorted(body.all_qubits())
    psi_custom = TensorEngine().simulate(cirq_to_simple_circuit(body))
    psi_cirq = cirq.Simulator(dtype=np.complex128).simulate(body, qubit_order=qs).final_state_vector
    assert float(abs(np.vdot(psi_custom, psi_cirq)) ** 2) == pytest.approx(1.0, abs=1e-12)

    bench = benchmark_kronecker_vs_tensor(qubit_counts=(2, 4), depth=4)
    assert len(bench) == 2
    assert all(r["state_fidelity"] == pytest.approx(1.0, abs=1e-12) for r in bench)


def test_handbook_algorithms_ideal_and_pennylane():
    sim = QuantumSimulator()

    bv = build_bernstein_vazirani(secret="1011")
    res_bv = sim.run_ideal(bv.circuit, shots=512, seed=42)
    assert res_bv.probabilities.get("1011", 0.0) == pytest.approx(1.0)
    assert sim.cross_check_pennylane_ideal(bv.circuit).get("1011", 0.0) == pytest.approx(1.0, abs=1e-6)

    for msg in ("00", "01", "10", "11"):
        sdc = build_superdense_coding(message=msg)
        res_s = sim.run_ideal(sdc.circuit, shots=256, seed=42)
        assert res_s.probabilities.get(msg, 0.0) == pytest.approx(1.0)

    ha = build_quantum_half_adder(a=1, b=1)
    res_ha = sim.run_ideal(ha.circuit, shots=256, seed=42)
    assert res_ha.probabilities.get("01", 0.0) == pytest.approx(1.0)

    sud = build_grover_sudoku(iterations=2)
    res_sud = sim.run_ideal(sud.circuit, shots=1024, seed=42)
    valid_p = res_sud.probabilities.get("0110", 0.0) + res_sud.probabilities.get("1001", 0.0)
    assert valid_p > 0.90


def test_bloch_sphere_purity_shrinks_under_noise():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q), cirq.measure(q, key="m"))
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.15, measurement_prob=0.0)
    bvecs = compute_bloch_vectors_for_circuit(c, noise_config=noise)
    assert bvecs[0]["ideal_purity_radius"] == pytest.approx(1.0, abs=1e-6)
    assert bvecs[0]["noisy_purity_radius"] < 0.85
    fig = plot_bloch_sphere_plotly(
        (bvecs[0]["ideal_x"], bvecs[0]["ideal_y"], bvecs[0]["ideal_z"]),
        (bvecs[0]["noisy_x"], bvecs[0]["noisy_y"], bvecs[0]["noisy_z"]),
    )
    assert len(fig.data) >= 4


def test_qrng_bb84_superdense_and_qml_kernel():
    qrng = run_qrng_benchmark(num_qubits=8, shots=1024, biased_amp_damp=0.18, biased_readout=0.12, seed=42)
    assert qrng["ideal_audit"]["verdict"] == "PASS"
    assert qrng["noisy_audit"]["verdict"] == "FAIL"
    assert qrng["debiased_audit"]["verdict"] == "PASS"

    bb_safe = run_bb84_session(num_qubits=120, p_eve=0.0, channel_noise_prob=0.0, seed=42)
    assert bb_safe["qber"] == 0.0
    assert bb_safe["verdict"] == "SAFE_KEY_ESTABLISHED"

    bb_eve = run_bb84_session(num_qubits=160, p_eve=1.0, channel_noise_prob=0.0, seed=42)
    assert bb_eve["qber"] > 0.12
    assert bb_eve["verdict"] == "ABORT_INTRUSION_DETECTED"

    sdc_ok = run_superdense_messenger("HI", noise_config=None, eve_intercept=False, seed=42)
    assert sdc_ok["exact_match"] and sdc_ok["bit_error_rate"] == 0.0
    sdc_eve = run_superdense_messenger("HI", noise_config=None, eve_intercept=True, seed=42)
    assert sdc_eve["bit_error_rate"] > 0.15

    qml_res = run_quantum_kernel_reliability_benchmark(
        NoiseConfig.from_preset(NoiseType.COMPOSITE, strength=0.05),
        n_samples=18,
        shots_per_entry=128,
        seed=42,
    )
    assert qml_res.ideal_test_acc >= 0.50
    assert qml_res.kernel_mae_mitigated <= qml_res.kernel_mae_noisy + 0.05


def test_zne_global_local_folding_equivalence_and_decay_curve():
    ghz = build_ghz_state(num_qubits=3)
    eq = EquivalenceChecker()
    assert eq.verify(ghz.circuit, fold_global(ghz.circuit, 3)).passed
    assert eq.verify(ghz.circuit, fold_local_2q(ghz.circuit, 3)).passed

    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.04, measurement_prob=0.04)
    za = run_zne_decay_analysis(ghz, noise, scale_factors=(1, 3, 5), folding_mode="local_2q", shots=1024, seed=42)
    assert za.richardson_estimate > za.raw_success_by_scale[0]
    fig = plot_zne_decay_curve_plotly(za)
    assert len(fig.data) >= 4
