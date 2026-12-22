"""Pauli expectation value and stabilizer measurement engine (exposes phase & amplitude errors)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cirq

from config.experiment_config import NoiseConfig
from core.circuit_parser import sorted_qubits, strip_measurements
from core.quantum_simulator import QuantumSimulator


@dataclass
class PauliTermResult:
    pauli_label: str
    coefficient: float
    ideal_expectation: float
    noisy_expectation: float
    abs_error: float


@dataclass
class ObservableEvaluation:
    observable_name: str
    ideal_energy: float
    noisy_energy: float
    abs_error: float
    terms: List[PauliTermResult]


def _pauli_term_circuit(
    base_unitary: cirq.Circuit,
    qubits: List[cirq.Qid],
    pauli_string: str,
) -> Tuple[cirq.Circuit, List[int]]:
    rot_ops: List[cirq.Operation] = []
    active_indices: List[int] = []
    for i, ch in enumerate(pauli_string.upper()):
        if ch == "I":
            continue
        active_indices.append(i)
        if ch == "X":
            rot_ops.append(cirq.H(qubits[i]))
        elif ch == "Y":
            rot_ops.append((cirq.S**-1)(qubits[i]))
            rot_ops.append(cirq.H(qubits[i]))
        elif ch != "Z":
            raise ValueError(f"Invalid Pauli symbol '{ch}' in '{pauli_string}'.")

    c = base_unitary.copy()
    if rot_ops:
        c.append(rot_ops)
    if active_indices:
        c.append(cirq.measure(*[qubits[i] for i in active_indices], key="m"))
    else:
        c.append(cirq.measure(qubits[0], key="m"))
    return c, active_indices


def _expectation_from_counts(counts: Dict[str, int], active_indices: List[int]) -> float:
    if not active_indices:
        return 1.0
    total = sum(counts.values())
    if total == 0:
        return 0.0
    exp_val = 0.0
    for bitstring, cnt in counts.items():
        parity = bitstring.count("1") % 2
        sign = 1.0 if parity == 0 else -1.0
        exp_val += sign * (cnt / total)
    return float(exp_val)


def evaluate_pauli_observable(
    circuit: cirq.Circuit,
    noise_config: NoiseConfig,
    observable_preset: str = "stabilizer_xx_zz",
    shots: int = 1024,
    seed: int = 42,
    simulator: Optional[QuantumSimulator] = None,
) -> ObservableEvaluation:
    """Measure ideal vs noisy Pauli expectation values to detect phase + amplitude degradation."""
    sim = simulator or QuantumSimulator()
    qubits = sorted_qubits(circuit)
    n = len(qubits)
    body = strip_measurements(circuit)

    if observable_preset == "stabilizer_xx_zz":
        terms_spec = [("X" * n, 0.5), ("Z" * n, 0.5)]
        name = f"Entanglement Stabilizer 0.5(<{'X'*n}> + <{'Z'*n}>)"
    elif observable_preset == "transverse_ising":
        terms_spec = []
        for i in range(max(1, n - 1)):
            s = ["I"] * n
            s[i] = "Z"
            if n > 1:
                s[i + 1] = "Z"
            terms_spec.append(("".join(s), 1.0))
        for i in range(n):
            s = ["I"] * n
            s[i] = "X"
            terms_spec.append(("".join(s), 0.5))
        name = f"Transverse-Field Ising Hamiltonian ({n}Q)"
    else:
        terms_spec = []
        for i in range(n):
            s = ["I"] * n
            s[i] = "Z"
            terms_spec.append(("".join(s), 1.0 / n))
        name = f"Average Z Magnetization ({n}Q)"

    term_results: List[PauliTermResult] = []
    ideal_total = 0.0
    noisy_total = 0.0

    for idx, (pstr, coeff) in enumerate(terms_spec):
        meas_c, active_idx = _pauli_term_circuit(body, qubits, pstr)
        id_res = sim.run_ideal(meas_c, shots=shots, seed=seed + idx)
        no_res = sim.run_noisy(meas_c, noise_config=noise_config, shots=shots, seed=seed + idx)
        e_id = _expectation_from_counts(id_res.counts, active_idx)
        e_no = _expectation_from_counts(no_res.counts, active_idx)
        ideal_total += coeff * e_id
        noisy_total += coeff * e_no
        term_results.append(
            PauliTermResult(
                pauli_label=pstr,
                coefficient=coeff,
                ideal_expectation=e_id,
                noisy_expectation=e_no,
                abs_error=abs(e_id - e_no),
            )
        )

    return ObservableEvaluation(
        observable_name=name,
        ideal_energy=float(ideal_total),
        noisy_energy=float(noisy_total),
        abs_error=float(abs(ideal_total - noisy_total)),
        terms=term_results,
    )
