"""Pauli Twirling (Randomized Compiling) for CNOT/CZ gates to suppress coherent error bias."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cirq
import numpy as np

from config.experiment_config import NoiseConfig
from core.circuit_parser import get_measured_qubits, strip_measurements
from core.metrics import normalize_counts
from core.quantum_simulator import QuantumSimulator


# Exact 1-qubit Pauli basis
_PAULIS = [cirq.I, cirq.X, cirq.Y, cirq.Z]

# Precompute exact conjugation table: P_out = G * (P_in0 x P_in1) * G^\dagger (up to global phase)
def _build_2q_twirl_table(gate: cirq.Gate) -> List[Tuple[Tuple[cirq.Gate, cirq.Gate], Tuple[cirq.Gate, cirq.Gate]]]:
    q0, q1 = cirq.LineQubit.range(2)
    u_g = cirq.unitary(gate.on(q0, q1))
    pauli_mats = {p: cirq.unitary(p) for p in _PAULIS}
    table = []
    for p0 in _PAULIS:
        for p1 in _PAULIS:
            p_in = np.kron(pauli_mats[p0], pauli_mats[p1])
            target = u_g @ p_in @ u_g.conj().T
            # Find (q_out0, q_out1) matching target up to global phase (+1 or -1 or +/-i)
            matched = None
            for o0 in _PAULIS:
                for o1 in _PAULIS:
                    p_out = np.kron(pauli_mats[o0], pauli_mats[o1])
                    ov = abs(np.trace(p_out.conj().T @ target)) / 4.0
                    if ov > 0.999:
                        matched = (o0, o1)
                        break
                if matched is not None:
                    break
            if matched is not None:
                table.append(((p0, p1), matched))
    return table


_CNOT_TWIRL_TABLE = _build_2q_twirl_table(cirq.CNOT)
_CZ_TWIRL_TABLE = _build_2q_twirl_table(cirq.CZ)


def generate_pauli_twirled_circuit(circuit: cirq.Circuit, seed: int = 42) -> cirq.Circuit:
    """Wrap every CNOT and CZ gate with a random unitary-preserving 2Q Pauli frame."""
    rng = np.random.default_rng(seed)
    body = strip_measurements(circuit)
    m_qubits = get_measured_qubits(circuit)

    ops: List[cirq.Operation] = []
    for op in body.all_operations():
        if op.gate == cirq.CNOT and len(op.qubits) == 2:
            (p0, p1), (o0, o1) = _CNOT_TWIRL_TABLE[int(rng.integers(0, len(_CNOT_TWIRL_TABLE)))]
            q0, q1 = op.qubits
            if p0 != cirq.I:
                ops.append(p0(q0))
            if p1 != cirq.I:
                ops.append(p1(q1))
            ops.append(op)
            if o0 != cirq.I:
                ops.append(o0(q0))
            if o1 != cirq.I:
                ops.append(o1(q1))
        elif op.gate == cirq.CZ and len(op.qubits) == 2:
            (p0, p1), (o0, o1) = _CZ_TWIRL_TABLE[int(rng.integers(0, len(_CZ_TWIRL_TABLE)))]
            q0, q1 = op.qubits
            if p0 != cirq.I:
                ops.append(p0(q0))
            if p1 != cirq.I:
                ops.append(p1(q1))
            ops.append(op)
            if o0 != cirq.I:
                ops.append(o0(q0))
            if o1 != cirq.I:
                ops.append(o1(q1))
        else:
            ops.append(op)

    out = cirq.Circuit(ops)
    out.append(cirq.measure(*m_qubits, key="m"))
    return out


@dataclass
class PauliTwirlingResult:
    mitigated_probabilities: Dict[str, float]
    num_twirls: int
    total_shots_used: int
    overhead_ms: float


def run_pauli_twirling(
    circuit: cirq.Circuit,
    noise_config: NoiseConfig,
    simulator: Optional[QuantumSimulator] = None,
    num_twirls: int = 8,
    shots: int = 1024,
    seed: int = 42,
) -> PauliTwirlingResult:
    """Average shot probabilities across `num_twirls` randomly compiled Pauli-twirled circuits."""
    sim = simulator or QuantumSimulator()
    t0 = time.perf_counter()
    shots_per = max(100, shots // max(1, num_twirls))
    agg: Dict[str, float] = {}

    for k in range(num_twirls):
        tw_qc = generate_pauli_twirled_circuit(circuit, seed=seed + k * 31)
        res = sim.run_noisy(tw_qc, noise_config=noise_config, shots=shots_per, seed=seed + k)
        for bs, p in res.probabilities.items():
            agg[bs] = agg.get(bs, 0.0) + p / num_twirls

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PauliTwirlingResult(
        mitigated_probabilities=normalize_counts(agg),
        num_twirls=num_twirls,
        total_shots_used=shots_per * num_twirls,
        overhead_ms=elapsed_ms,
    )
