"""Unit tests for circuit construction, OpenQASM parsing, validation, and structural analysis."""

import pytest

from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import (
    build_bell_state,
    build_circuit_from_gate_list,
    build_deutsch_jozsa,
    build_ghz_state,
    build_grover_search,
    build_qft,
    build_quantum_teleportation,
    circuit_to_qasm2,
    parse_qasm2_safe,
)
from core.quantum_simulator import QuantumSimulator


def test_all_six_example_circuits_ideal_and_pennylane_crosscheck():
    sim = QuantumSimulator()

    # 1. Bell state
    bell = build_bell_state()
    res = sim.run_ideal(bell.circuit, shots=2048, seed=42)
    assert set(res.probabilities.keys()).issubset({"00", "11"})
    assert abs(res.probabilities.get("00", 0) - 0.5) < 0.05
    pl = sim.cross_check_pennylane_ideal(bell.circuit)
    assert abs(pl["00"] - 0.5) < 1e-6 and abs(pl["11"] - 0.5) < 1e-6

    # 2. GHZ state
    ghz = build_ghz_state(num_qubits=3)
    res = sim.run_ideal(ghz.circuit, shots=2048, seed=42)
    assert set(res.probabilities.keys()).issubset({"000", "111"})
    pl = sim.cross_check_pennylane_ideal(ghz.circuit)
    assert abs(pl["000"] - 0.5) < 1e-6 and abs(pl["111"] - 0.5) < 1e-6

    # 3. Quantum Teleportation (q2 is bitstring[-1], must be 0 with probability 1.0)
    tele = build_quantum_teleportation()
    res = sim.run_ideal(tele.circuit, shots=2048, seed=42)
    assert all(k[-1] == "0" for k in res.probabilities.keys())
    pl = sim.cross_check_pennylane_ideal(tele.circuit)
    assert sum(v for k, v in pl.items() if k[-1] == "0") > 0.999999

    # 4. Deutsch-Jozsa balanced (all input bits = 1)
    dj = build_deutsch_jozsa(num_qubits=3, balanced=True)
    res = sim.run_ideal(dj.circuit, shots=1024, seed=42)
    assert res.probabilities.get("11", 0.0) == pytest.approx(1.0)
    pl = sim.cross_check_pennylane_ideal(dj.circuit)
    assert pl.get("11", 0.0) == pytest.approx(1.0, abs=1e-6)

    # 5. Grover search 3Q target |101>
    grover = build_grover_search(num_qubits=3, marked_state="101")
    res = sim.run_ideal(grover.circuit, shots=2048, seed=42)
    assert res.probabilities.get("101", 0.0) > 0.90
    pl = sim.cross_check_pennylane_ideal(grover.circuit)
    assert pl.get("101", 0.0) == pytest.approx(0.9453125, abs=1e-5)

    # 6. QFT on |+>^3 -> |000>
    qft = build_qft(num_qubits=3)
    res = sim.run_ideal(qft.circuit, shots=1024, seed=42)
    assert res.probabilities.get("000", 0.0) == pytest.approx(1.0)
    pl = sim.cross_check_pennylane_ideal(qft.circuit)
    assert pl.get("000", 0.0) == pytest.approx(1.0, abs=1e-6)


def test_circuit_analysis_depth_gates_and_opportunities():
    bell_clean = build_bell_state(redundant_pattern=False)
    a_clean = analyze_circuit(bell_clean.circuit)
    assert a_clean.num_qubits == 2
    assert a_clean.gate_count == 2
    assert a_clean.two_qubit_gate_count == 1
    assert a_clean.circuit_depth == 2
    assert a_clean.connected_qubit_components == 1

    bell_red = build_bell_state(redundant_pattern=True)
    a_red = analyze_circuit(bell_red.circuit)
    assert a_red.gate_count == 8
    assert a_red.circuit_depth > a_clean.circuit_depth
    assert len(a_red.optimization_opportunities) >= 2


def test_safe_qasm_and_gate_list_parsing_and_security():
    bell = build_bell_state()
    qasm = circuit_to_qasm2(bell.circuit)
    parsed = parse_qasm2_safe(qasm, name="bell_qasm")
    assert len(parsed.circuit.all_qubits()) == 2

    built = build_circuit_from_gate_list(
        2,
        [{"gate": "h", "qubits": [0]}, {"gate": "cx", "qubits": [0, 1]}],
    )
    assert analyze_circuit(built.circuit).gate_count == 2

    with pytest.raises(ValueError):
        parse_qasm2_safe("import os; os.system('echo bad')")

    with pytest.raises(ValueError):
        build_circuit_from_gate_list(15, [{"gate": "h", "qubits": [0]}])
