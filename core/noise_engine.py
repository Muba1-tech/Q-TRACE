"""Quantum noise channel injection for Cirq circuits across 6 physical noise mechanisms."""

from __future__ import annotations

from typing import List

import cirq

from config.experiment_config import NoiseConfig, NoiseType


def _gate_noise_ops(config: NoiseConfig, qubits: tuple[cirq.Qid, ...]) -> List[cirq.Operation]:
    """Build physical Kraus / Pauli noise operations applied after a gate on `qubits`."""
    ops: List[cirq.Operation] = []
    n_q = len(qubits)

    if config.bit_flip_prob > 0.0:
        ch = cirq.bit_flip(p=config.bit_flip_prob)
        for q in qubits:
            ops.append(ch.on(q))

    if config.phase_flip_prob > 0.0:
        ch = cirq.phase_flip(p=config.phase_flip_prob)
        for q in qubits:
            ops.append(ch.on(q))

    if n_q == 1 and config.single_qubit_depolarizing > 0.0:
        ops.append(cirq.depolarize(p=config.single_qubit_depolarizing, n_qubits=1).on(qubits[0]))
    elif n_q == 2:
        p2 = config.two_qubit_depolarizing
        if p2 == 0.0 and config.noise_type == NoiseType.DEPOLARIZING and config.single_qubit_depolarizing > 0.0:
            p2 = min(0.75, config.single_qubit_depolarizing * 2.0)
        if p2 > 0.0:
            ops.append(cirq.depolarize(p=p2, n_qubits=2).on(*qubits))
    elif n_q > 2 and config.two_qubit_depolarizing > 0.0:
        for q in qubits:
            ops.append(cirq.depolarize(p=min(0.75, config.two_qubit_depolarizing / n_q), n_qubits=1).on(q))

    if config.amplitude_damping_gamma > 0.0:
        ch = cirq.amplitude_damp(gamma=config.amplitude_damping_gamma)
        for q in qubits:
            ops.append(ch.on(q))

    if config.phase_damping_gamma > 0.0:
        ch = cirq.phase_damp(gamma=config.phase_damping_gamma)
        for q in qubits:
            ops.append(ch.on(q))

    return ops


def inject_noise(circuit: cirq.Circuit, config: NoiseConfig) -> cirq.Circuit:
    """Return a noisy Cirq Circuit with per-moment gate noise and pre-measurement readout error.

    - Gate channels act immediately after each unitary operation in its moment.
    - Measurement readout error acts as a symmetric classical bit-flip channel immediately
      prior to projective measurement.
    """
    if config.noise_type == NoiseType.NONE and config.effective_intensity() == 0.0:
        return circuit.copy()

    # Decompose 3+ qubit gates into <= 2-qubit physical gates before inserting gate noise
    has_3q = any(len(op.qubits) > 2 and not cirq.is_measurement(op) for op in circuit.all_operations())
    base = (
        cirq.Circuit(cirq.decompose(circuit.all_operations(), keep=lambda op: len(op.qubits) <= 2 or cirq.is_measurement(op)))
        if has_3q
        else circuit
    )

    noisy_moments: List[cirq.Moment] = []
    for moment in base:
        gate_ops: List[cirq.Operation] = []
        noise_ops: List[cirq.Operation] = []
        ro_ops: List[cirq.Operation] = []
        meas_ops: List[cirq.Operation] = []

        for op in moment.operations:
            if cirq.is_measurement(op):
                if config.measurement_error_prob > 0.0:
                    ro_ch = cirq.bit_flip(p=config.measurement_error_prob)
                    for q in op.qubits:
                        ro_ops.append(ro_ch.on(q))
                meas_ops.append(op)
            else:
                gate_ops.append(op)
                noise_ops.extend(_gate_noise_ops(config, op.qubits))

        if gate_ops:
            noisy_moments.append(cirq.Moment(gate_ops))
        if noise_ops:
            noisy_moments.extend(cirq.Circuit(noise_ops).moments)
        if ro_ops:
            noisy_moments.extend(cirq.Circuit(ro_ops).moments)
        if meas_ops:
            noisy_moments.append(cirq.Moment(meas_ops))

    return cirq.Circuit(noisy_moments)
