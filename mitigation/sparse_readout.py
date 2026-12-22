"""Sparse Subspace (M3-style) Readout Error Mitigation scaling past 8 qubits."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import cirq
import numpy as np

from config.experiment_config import NoiseConfig
from core.circuit_parser import get_measured_qubits
from core.metrics import normalize_counts
from core.quantum_simulator import QuantumSimulator
from mitigation.measurement_mitigation import _project_to_simplex


@dataclass
class SparseReadoutResult:
    mitigated_probabilities: Dict[str, float]
    subspace_size: int
    calibration_shots: int
    overhead_ms: float


def apply_sparse_readout_mitigation(
    circuit: cirq.Circuit,
    noisy_counts: Dict[str, int],
    noise_config: NoiseConfig,
    simulator: Optional[QuantumSimulator] = None,
    calibration_shots: int = 1024,
    seed: int = 42,
    max_subspace: int = 256,
) -> SparseReadoutResult:
    """M3-style subspace readout inversion restricted to observed bitstrings + top neighbors."""
    sim = simulator or QuantumSimulator()
    t0 = time.perf_counter()
    m = max(1, len(get_measured_qubits(circuit)))
    qubits = cirq.LineQubit.range(m)

    c0 = cirq.Circuit(cirq.I.on_each(*qubits), cirq.measure(*qubits, key="m"))
    c1 = cirq.Circuit(cirq.X.on_each(*qubits), cirq.measure(*qubits, key="m"))
    res0 = sim.run_noisy(c0, noise_config=noise_config, shots=calibration_shots, seed=seed)
    res1 = sim.run_noisy(c1, noise_config=noise_config, shots=calibration_shots, seed=seed + 1)

    per_q: List[np.ndarray] = []
    for qi in range(m):
        p10 = sum(p for bs, p in res0.probabilities.items() if bs[qi] == "1")
        p01 = sum(p for bs, p in res1.probabilities.items() if bs[qi] == "0")
        per_q.append(np.array([[1.0 - p10, p01], [p10, 1.0 - p01]], dtype=float))

    p_noisy = normalize_counts(noisy_counts)
    # Build subspace from observed bitstrings (plus Hamming-1 neighbors of top 8 observed states)
    observed = sorted(p_noisy.keys(), key=lambda b: p_noisy[b], reverse=True)
    subspace_set = set(observed[:max_subspace])
    for bs in observed[:8]:
        for qi in range(m):
            if len(subspace_set) >= max_subspace:
                break
            flipped = bs[:qi] + ("1" if bs[qi] == "0" else "0") + bs[qi + 1 :]
            subspace_set.add(flipped)

    subspace = sorted(subspace_set)
    k = len(subspace)
    if k == 0:
        return SparseReadoutResult(p_noisy, 0, calibration_shots * 2, (time.perf_counter() - t0) * 1000.0)

    # Construct k x k subspace transition matrix A[i, j] = P(measure s_i | true s_j)
    mat_sub = np.ones((k, k), dtype=float)
    for qi in range(m):
        col_bits = np.array([int(s[qi]) for s in subspace], dtype=int)
        q_block = per_q[qi][np.ix_(col_bits, col_bits)]
        mat_sub *= q_block

    y = np.array([p_noisy.get(s, 0.0) for s in subspace], dtype=float)
    reg = 1e-4 * np.eye(k)
    x_raw = np.linalg.solve(mat_sub.T @ mat_sub + reg, mat_sub.T @ y)
    x_proj = _project_to_simplex(x_raw)

    mitigated = {subspace[i]: float(x_proj[i]) for i in range(k) if x_proj[i] > 1e-6}
    mitigated = normalize_counts(mitigated)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SparseReadoutResult(
        mitigated_probabilities=mitigated,
        subspace_size=k,
        calibration_shots=calibration_shots * 2,
        overhead_ms=elapsed_ms,
    )
