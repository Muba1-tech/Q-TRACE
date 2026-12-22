"""Measurement error (readout) calibration and confusion-matrix inversion mitigation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cirq
import numpy as np

from config.experiment_config import NoiseConfig
from core.circuit_parser import get_measured_qubits
from core.metrics import normalize_counts
from core.quantum_simulator import QuantumSimulator


@dataclass
class ReadoutMitigationResult:
    mitigated_probabilities: Dict[str, float]
    confusion_matrix: np.ndarray
    calibration_shots: int
    overhead_ms: float
    calibration_circuits_run: int


def _project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {p >= 0, sum(p) = 1}."""
    n = len(v)
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.full(n, 1.0 / n)
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def calibrate_readout_tensored(
    num_measured_qubits: int,
    noise_config: NoiseConfig,
    simulator: QuantumSimulator,
    calibration_shots: int = 1024,
    seed: int = 42,
) -> Tuple[np.ndarray, float, int]:
    """Calibrate per-qubit 2x2 readout confusion matrices and build tensored 2^m x 2^m matrix.

    Running |0...0> and |1...1> calibration circuits requires only 2 circuits regardless of m
    (assuming independent symmetric/asymmetric single-qubit readout noise), keeping overhead O(1).
    """
    t0 = time.perf_counter()
    m = max(1, num_measured_qubits)
    qubits = cirq.LineQubit.range(m)

    # Circuit 0: prepare |0...0>, measure
    c0 = cirq.Circuit(cirq.I.on_each(*qubits), cirq.measure(*qubits, key="m"))
    # Circuit 1: prepare |1...1>, measure
    c1 = cirq.Circuit(cirq.X.on_each(*qubits), cirq.measure(*qubits, key="m"))

    res0 = simulator.run_noisy(c0, noise_config=noise_config, shots=calibration_shots, seed=seed)
    res1 = simulator.run_noisy(c1, noise_config=noise_config, shots=calibration_shots, seed=seed + 1)

    per_qubit_mats: List[np.ndarray] = []
    for qi in range(m):
        # P(measured=1 | prepared=0) on qubit qi
        p1_given_0 = sum(p for bs, p in res0.probabilities.items() if bs[qi] == "1")
        # P(measured=0 | prepared=1) on qubit qi
        p0_given_1 = sum(p for bs, p in res1.probabilities.items() if bs[qi] == "0")
        mat_i = np.array(
            [
                [1.0 - p1_given_0, p0_given_1],
                [p1_given_0, 1.0 - p0_given_1],
            ],
            dtype=float,
        )
        per_qubit_mats.append(mat_i)

    full_mat = per_qubit_mats[0]
    for mat_i in per_qubit_mats[1:]:
        full_mat = np.kron(full_mat, mat_i)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return full_mat, elapsed_ms, 2


def apply_measurement_mitigation(
    circuit: cirq.Circuit,
    noisy_counts: Dict[str, int],
    noise_config: NoiseConfig,
    simulator: Optional[QuantumSimulator] = None,
    calibration_shots: int = 1024,
    seed: int = 42,
) -> ReadoutMitigationResult:
    """Calibrate readout confusion matrix M and solve M * p_ideal ≈ p_noisy on simplex."""
    sim = simulator or QuantumSimulator()
    m_qubits = get_measured_qubits(circuit)
    m = len(m_qubits)
    if m > 8:
        # Safety cap on 2^m matrix inversion
        return ReadoutMitigationResult(
            mitigated_probabilities=normalize_counts(noisy_counts),
            confusion_matrix=np.eye(1),
            calibration_shots=0,
            overhead_ms=0.0,
            calibration_circuits_run=0,
        )

    mat, overhead_ms, n_cal = calibrate_readout_tensored(
        num_measured_qubits=m,
        noise_config=noise_config,
        simulator=sim,
        calibration_shots=calibration_shots,
        seed=seed,
    )

    dim = 2**m
    p_noisy = normalize_counts(noisy_counts)
    y = np.array([p_noisy.get(format(i, f"0{m}b"), 0.0) for i in range(dim)], dtype=float)

    # Regularized linear inversion + simplex projection
    t_inv = time.perf_counter()
    reg = 1e-4 * np.eye(dim)
    x_raw = np.linalg.solve(mat.T @ mat + reg, mat.T @ y)
    x_proj = _project_to_simplex(x_raw)
    inv_ms = (time.perf_counter() - t_inv) * 1000.0

    mitigated = {
        format(i, f"0{m}b"): float(x_proj[i])
        for i in range(dim)
        if x_proj[i] > 1e-6
    }
    mitigated = normalize_counts(mitigated)
    return ReadoutMitigationResult(
        mitigated_probabilities=mitigated,
        confusion_matrix=mat,
        calibration_shots=calibration_shots * n_cal,
        overhead_ms=overhead_ms + inv_ms,
        calibration_circuits_run=n_cal,
    )
