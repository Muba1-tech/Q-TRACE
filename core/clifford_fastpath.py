"""Large-scale polynomial-time Clifford / Stabilizer simulator (20 to 50+ qubits)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cirq

from config.experiment_config import NoiseConfig
from core.circuit_parser import sorted_qubits
from core.metrics import normalize_counts


@dataclass
class CliffordSimulationResult:
    num_qubits: int
    shots: int
    counts: Dict[str, int]
    probabilities: Dict[str, float]
    success_probability: float
    elapsed_ms: float
    noise_applied: str


def build_scalable_ghz_clifford(num_qubits: int = 24) -> cirq.Circuit:
    """Construct an n-qubit GHZ Clifford circuit (scalable to 50+ qubits)."""
    n = max(2, min(60, int(num_qubits)))
    q = cirq.LineQubit.range(n)
    ops: List[cirq.Operation] = [cirq.H(q[0])]
    for i in range(n - 1):
        ops.append(cirq.CNOT(q[i], q[i + 1]))
    ops.append(cirq.measure(*q, key="m"))
    return cirq.Circuit(ops)


def build_scalable_qec_repetition_clifford(num_blocks: int = 5) -> cirq.Circuit:
    """Construct a multi-block 3-qubit repetition code syndrome circuit (5 * num_blocks qubits)."""
    blocks = max(1, min(10, int(num_blocks)))
    total_q = 5 * blocks
    q = cirq.LineQubit.range(total_q)
    ops: List[cirq.Operation] = []
    for b in range(blocks):
        base = 5 * b
        # Logical |111> encoding + parity checks Z0Z1, Z1Z2
        ops.extend([
            cirq.X(q[base]),
            cirq.CNOT(q[base], q[base + 1]),
            cirq.CNOT(q[base], q[base + 2]),
            cirq.CNOT(q[base], q[base + 3]),
            cirq.CNOT(q[base + 1], q[base + 3]),
            cirq.CNOT(q[base + 1], q[base + 4]),
            cirq.CNOT(q[base + 2], q[base + 4]),
        ])
    ops.append(cirq.measure(*q, key="m"))
    return cirq.Circuit(ops)


def inject_clifford_pauli_noise(
    circuit: cirq.Circuit,
    noise_config: NoiseConfig,
) -> cirq.Circuit:
    """Inject pure stabilizer-compatible Pauli noise (bit-flip, phase-flip, depolarize, readout)."""
    moments: List[cirq.Moment] = []
    for moment in circuit.moments:
        g_ops: List[cirq.Operation] = []
        n_ops: List[cirq.Operation] = []
        ro_ops: List[cirq.Operation] = []
        m_ops: List[cirq.Operation] = []

        for op in moment.operations:
            if cirq.is_measurement(op):
                if noise_config.measurement_error_prob > 0:
                    for q in op.qubits:
                        ro_ops.append(cirq.bit_flip(noise_config.measurement_error_prob).on(q))
                m_ops.append(op)
            else:
                g_ops.append(op)
                if noise_config.bit_flip_prob > 0:
                    for q in op.qubits:
                        n_ops.append(cirq.bit_flip(noise_config.bit_flip_prob).on(q))
                if noise_config.phase_flip_prob > 0:
                    for q in op.qubits:
                        n_ops.append(cirq.phase_flip(noise_config.phase_flip_prob).on(q))
                if len(op.qubits) == 1 and noise_config.single_qubit_depolarizing > 0:
                    n_ops.append(cirq.depolarize(noise_config.single_qubit_depolarizing, n_qubits=1).on(op.qubits[0]))
                elif len(op.qubits) == 2 and noise_config.two_qubit_depolarizing > 0:
                    # CliffordSimulator supports 1-qubit Pauli/depolarizing channels; apply per-qubit marginals
                    p_q = min(0.45, noise_config.two_qubit_depolarizing * 0.5)
                    for qq in op.qubits:
                        n_ops.append(cirq.depolarize(p_q, n_qubits=1).on(qq))

        if g_ops:
            moments.append(cirq.Moment(g_ops))
        if n_ops:
            moments.extend(cirq.Circuit(n_ops).moments)
        if ro_ops:
            moments.extend(cirq.Circuit(ro_ops).moments)
        if m_ops:
            moments.append(cirq.Moment(m_ops))
    return cirq.Circuit(moments)


def run_clifford_fastpath(
    circuit: cirq.Circuit,
    noise_config: Optional[NoiseConfig] = None,
    shots: int = 512,
    seed: int = 42,
    expected_outcomes: Optional[set[str]] = None,
) -> CliffordSimulationResult:
    """Simulate a Clifford circuit up to 60 qubits using Cirq's O(n^2) CliffordSimulator."""
    qubits = sorted_qubits(circuit)
    n = len(qubits)
    if n > 60:
        raise ValueError("Clifford fast-path capped at 60 qubits.")

    work = circuit
    noise_label = "noiseless"
    if noise_config is not None and noise_config.effective_intensity() > 0.0:
        work = inject_clifford_pauli_noise(circuit, noise_config)
        noise_label = f"pauli_{noise_config.noise_type.value}"

    sim = cirq.CliffordSimulator(seed=seed)
    t0 = time.perf_counter()
    res = sim.run(work, repetitions=shots)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Extract measurement key
    key = next(cirq.measurement_key_name(op) for op in work.all_operations() if cirq.is_measurement(op))
    arr = res.measurements[key]
    counts: Dict[str, int] = {}
    for row in arr:
        bs = "".join(str(int(b)) for b in row)
        counts[bs] = counts.get(bs, 0) + 1
    probs = normalize_counts(counts)

    if expected_outcomes:
        succ = sum(probs.get(k, 0.0) for k in expected_outcomes)
    else:
        # Default GHZ parity check (all-0 or all-1)
        succ = probs.get("0" * n, 0.0) + probs.get("1" * n, 0.0)

    return CliffordSimulationResult(
        num_qubits=n,
        shots=shots,
        counts=counts,
        probabilities=probs,
        success_probability=float(succ),
        elapsed_ms=elapsed_ms,
        noise_applied=noise_label,
    )
