"""Dynamical Decoupling (CPMG X-X and XY4) error suppression on idle qubit moments."""

from __future__ import annotations

from typing import List

import cirq

from core.circuit_parser import get_measured_qubits, sorted_qubits, strip_measurements


def apply_dynamical_decoupling(
    circuit: cirq.Circuit,
    sequence: str = "cpmg",
) -> cirq.Circuit:
    """Insert unitary-preserving Dynamical Decoupling pulses on idle qubits during multi-qubit moments.

    - `cpmg`: inserts X-X (identity) on qubits idle during any >=2-qubit entangling moment.
    - `xy4`: inserts X-Y-X-Y (-I, global phase -1) on qubits idle during >=2-qubit entangling moments.
    """
    qubits = sorted_qubits(circuit)
    body = strip_measurements(circuit)
    m_qubits = get_measured_qubits(circuit)

    pulse_gates = (
        [cirq.X, cirq.Y, cirq.X, cirq.Y]
        if sequence.lower() == "xy4"
        else [cirq.X, cirq.X]
    )

    new_moments: List[cirq.Moment] = []
    for moment in body.moments:
        has_2q = any(len(op.qubits) >= 2 for op in moment.operations)
        if not has_2q:
            new_moments.append(moment)
            continue

        busy = {q for op in moment.operations for q in op.qubits}
        idle = [q for q in qubits if q not in busy]
        new_moments.append(moment)
        if idle:
            for g in pulse_gates:
                new_moments.append(cirq.Moment(g.on(q) for q in idle))

    out = cirq.Circuit(new_moments)
    out.append(cirq.measure(*m_qubits, key="m"))
    return out
