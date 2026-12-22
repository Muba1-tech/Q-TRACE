"""Deterministic ideal and noisy quantum simulation engine (Cirq primary + PennyLane cross-check)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

import cirq
import numpy as np

from config.experiment_config import NoiseConfig
from config.settings import get_settings
from core.circuit_parser import get_measured_qubits, sorted_qubits, validate_circuit
from core.metrics import normalize_counts
from core.noise_engine import inject_noise


@dataclass
class SimulationResult:
    counts: Dict[str, int]
    probabilities: Dict[str, float]
    shots: int
    seed: int
    backend_name: str
    elapsed_ms: float
    is_noisy: bool


class QuantumSimulator:
    """Bounded, reproducible quantum circuit simulator using Cirq and PennyLane cross-check."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def _validate_inputs(self, circuit: cirq.Circuit, shots: int) -> None:
        validate_circuit(circuit)
        if shots < self.settings.min_shots or shots > self.settings.max_shots:
            raise ValueError(
                f"Shots ({shots}) must be between {self.settings.min_shots} and {self.settings.max_shots}."
            )

    @staticmethod
    def _ensure_measurements(circuit: cirq.Circuit) -> tuple[cirq.Circuit, str]:
        for op in circuit.all_operations():
            if cirq.is_measurement(op):
                key = cirq.measurement_key_name(op)
                return circuit, key
        c = circuit.copy()
        qs = sorted_qubits(c)
        c.append(cirq.measure(*qs, key="m"))
        return c, "m"

    @staticmethod
    def _result_to_counts(result: cirq.Result, key: str, width: int) -> Dict[str, int]:
        arr = result.measurements[key]
        counts: Dict[str, int] = {}
        for row in arr:
            bitstr = "".join(str(int(b)) for b in row)
            if len(bitstr) < width:
                bitstr = bitstr.zfill(width)
            counts[bitstr] = counts.get(bitstr, 0) + 1
        return counts

    def run_ideal(
        self,
        circuit: cirq.Circuit,
        shots: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> SimulationResult:
        """Execute noiseless statevector shot simulation on Cirq Simulator."""
        shots_val = int(shots or self.settings.default_shots)
        seed_val = int(self.settings.default_seed if seed is None else seed)
        self._validate_inputs(circuit, shots_val)
        sim_qc, key = self._ensure_measurements(circuit)
        m_qubits = get_measured_qubits(sim_qc)

        sim = cirq.Simulator(seed=seed_val)
        t0 = time.perf_counter()
        result = sim.run(sim_qc, repetitions=shots_val)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms / 1000.0 > self.settings.simulation_timeout_seconds:
            raise TimeoutError("Ideal simulation exceeded configured timeout.")

        counts = self._result_to_counts(result, key=key, width=len(m_qubits))
        probs = normalize_counts(counts)
        return SimulationResult(
            counts=counts,
            probabilities=probs,
            shots=shots_val,
            seed=seed_val,
            backend_name="cirq_ideal_simulator",
            elapsed_ms=elapsed_ms,
            is_noisy=False,
        )

    def run_noisy(
        self,
        circuit: cirq.Circuit,
        noise_config: NoiseConfig,
        shots: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> SimulationResult:
        """Execute noisy Kraus/density-matrix simulation via Cirq DensityMatrixSimulator."""
        shots_val = int(shots or self.settings.default_shots)
        seed_val = int(self.settings.default_seed if seed is None else seed)
        self._validate_inputs(circuit, shots_val)

        if noise_config.noise_type.value == "none" and noise_config.effective_intensity() == 0.0:
            return self.run_ideal(circuit, shots=shots_val, seed=seed_val)

        sim_qc, key = self._ensure_measurements(circuit)
        m_qubits = get_measured_qubits(sim_qc)
        noisy_qc = inject_noise(sim_qc, noise_config)

        # DensityMatrixSimulator supports full Kraus channels (amplitude/phase damping, depolarizing, Pauli)
        sim = cirq.DensityMatrixSimulator(seed=seed_val)
        t0 = time.perf_counter()
        result = sim.run(noisy_qc, repetitions=shots_val)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms / 1000.0 > self.settings.simulation_timeout_seconds:
            raise TimeoutError("Noisy simulation exceeded configured timeout.")

        counts = self._result_to_counts(result, key=key, width=len(m_qubits))
        probs = normalize_counts(counts)
        return SimulationResult(
            counts=counts,
            probabilities=probs,
            shots=shots_val,
            seed=seed_val,
            backend_name=f"cirq_density_matrix_{noise_config.noise_type.value}",
            elapsed_ms=elapsed_ms,
            is_noisy=True,
        )

    def cross_check_pennylane_ideal(self, circuit: cirq.Circuit) -> Dict[str, float]:
        """Independent exact ideal probability vector via PennyLane `default.qubit` (n <= 6).

        Compiles unitary matrices per Cirq operation via `qml.QubitUnitary` over matching wires,
        ensuring exact cross-backend agreement for any supported gate decomposition.
        """
        import pennylane as qml

        qubits = sorted_qubits(circuit)
        n = len(qubits)
        if n > 6:
            raise ValueError("PennyLane cross-check is bounded to <= 6 qubits.")
        q_to_idx = {q: i for i, q in enumerate(qubits)}
        measured = get_measured_qubits(circuit)
        wire_order = [q_to_idx[q] for q in measured]

        unitary_ops = [op for op in circuit.all_operations() if not cirq.is_measurement(op)]
        dev = qml.device("default.qubit", wires=n)

        @qml.qnode(dev)
        def circuit_qnode():
            for op in unitary_ops:
                wires = [q_to_idx[q] for q in op.qubits]
                u = cirq.unitary(op)
                qml.QubitUnitary(u, wires=wires)
            return qml.probs(wires=wire_order)

        probs_arr = np.asarray(circuit_qnode(), dtype=float)
        m = len(wire_order)
        out: Dict[str, float] = {}
        for idx, p in enumerate(probs_arr):
            if p > 1e-12:
                out[format(idx, f"0{m}b")] = float(p)
        return out
