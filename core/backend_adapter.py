"""Pluggable Quantum Backend Abstraction & OpenQASM 3.0 Portable Exporter."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any, Dict, List

import cirq

from config.experiment_config import NoiseConfig
from core.circuit_parser import sorted_qubits
from core.quantum_simulator import QuantumSimulator, SimulationResult


def circuit_to_qasm3(circuit: cirq.Circuit) -> str:
    """Export a Cirq circuit to portable OpenQASM 3.0 syntax for IBM Quantum / modern runtimes."""
    qubits = sorted_qubits(circuit)
    q_to_idx = {q: i for i, q in enumerate(qubits)}
    n = len(qubits)
    lines: List[str] = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{n}] q;",
        f"bit[{n}] c;",
    ]
    for op in circuit.all_operations():
        qs = [q_to_idx[q] for q in op.qubits]
        if cirq.is_measurement(op):
            for ci, qi in enumerate(qs):
                lines.append(f"c[{ci}] = measure q[{qi}];")
            continue
        gate = op.gate
        if gate == cirq.H:
            lines.append(f"h q[{qs[0]}];")
        elif gate == cirq.X:
            lines.append(f"x q[{qs[0]}];")
        elif gate == cirq.Y:
            lines.append(f"y q[{qs[0]}];")
        elif gate == cirq.Z:
            lines.append(f"z q[{qs[0]}];")
        elif gate == cirq.S:
            lines.append(f"s q[{qs[0]}];")
        elif gate == cirq.T:
            lines.append(f"t q[{qs[0]}];")
        elif gate == cirq.CNOT:
            lines.append(f"cx q[{qs[0]}], q[{qs[1]}];")
        elif gate == cirq.CZ:
            lines.append(f"cz q[{qs[0]}], q[{qs[1]}];")
        elif gate == cirq.SWAP:
            lines.append(f"swap q[{qs[0]}], q[{qs[1]}];")
        elif isinstance(gate, cirq.Rx):
            lines.append(f"rx({gate._rads:.6f}) q[{qs[0]}];")
        elif isinstance(gate, cirq.Ry):
            lines.append(f"ry({gate._rads:.6f}) q[{qs[0]}];")
        elif isinstance(gate, cirq.Rz):
            lines.append(f"rz({gate._rads:.6f}) q[{qs[0]}];")
        elif isinstance(gate, cirq.ZPowGate):
            lines.append(f"p({float(gate.exponent) * 3.141592653589793:.6f}) q[{qs[0]}];")
        elif isinstance(gate, cirq.CZPowGate):
            lines.append(f"cp({float(gate.exponent) * 3.141592653589793:.6f}) q[{qs[0]}], q[{qs[1]}];")
        else:
            # Generic fallback comment + decomposed ops if needed
            lines.append(f"// op: {op}")
    return "\n".join(lines) + "\n"


class QuantumBackendAdapter(ABC):
    """Unified execution interface decoupling Q-TRACE agents from a single quantum SDK."""

    backend_id: str

    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    def execute_ideal(self, circuit: cirq.Circuit, shots: int, seed: int) -> SimulationResult:
        pass

    @abstractmethod
    def execute_noisy(
        self, circuit: cirq.Circuit, noise_config: NoiseConfig, shots: int, seed: int
    ) -> SimulationResult:
        pass


class CirqLocalBackend(QuantumBackendAdapter):
    backend_id = "cirq_local_density_matrix"

    def __init__(self) -> None:
        self._sim = QuantumSimulator()

    def is_available(self) -> bool:
        return True

    def execute_ideal(self, circuit: cirq.Circuit, shots: int, seed: int) -> SimulationResult:
        return self._sim.run_ideal(circuit, shots=shots, seed=seed)

    def execute_noisy(
        self, circuit: cirq.Circuit, noise_config: NoiseConfig, shots: int, seed: int
    ) -> SimulationResult:
        return self._sim.run_noisy(circuit, noise_config=noise_config, shots=shots, seed=seed)


class OptionalQiskitBackend(QuantumBackendAdapter):
    """Optional Qiskit / IBM Runtime adapter active when Qiskit native DLLs are permitted by OS policy."""

    backend_id = "qiskit_optional_adapter"

    def is_available(self) -> bool:
        try:
            importlib.import_module("qiskit")
            importlib.import_module("qiskit_aer")
            return True
        except Exception:
            return False

    def status_report(self) -> Dict[str, Any]:
        avail = self.is_available()
        return {
            "backend_id": self.backend_id,
            "available": avail,
            "note": (
                "Qiskit + Aer loaded natively."
                if avail
                else "Unavailable on this host (Windows Application Control blocks _accelerate.pyd); CirqLocalBackend active."
            ),
        }

    def execute_ideal(self, circuit: cirq.Circuit, shots: int, seed: int) -> SimulationResult:
        if not self.is_available():
            raise RuntimeError("Qiskit backend is not available on this host.")
        import time
        from qiskit.qasm2 import loads as qasm2_loads
        from qiskit_aer import AerSimulator
        from core.metrics import normalize_counts

        qc = qasm2_loads(circuit.to_qasm())
        if qc.num_clbits == 0:
            qc.measure_all()
        sim = AerSimulator()
        t0 = time.perf_counter()
        counts = {str(k): int(v) for k, v in sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts().items()}
        return SimulationResult(
            counts=counts,
            probabilities=normalize_counts(counts),
            shots=shots,
            seed=seed,
            backend_name="qiskit_aer_ideal",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            is_noisy=False,
        )

    def execute_noisy(
        self, circuit: cirq.Circuit, noise_config: NoiseConfig, shots: int, seed: int
    ) -> SimulationResult:
        if not self.is_available():
            raise RuntimeError("Qiskit backend is not available on this host.")
        import time
        from qiskit.qasm2 import loads as qasm2_loads
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import (
            NoiseModel,
            ReadoutError,
            amplitude_damping_error,
            depolarizing_error,
            pauli_error,
            phase_damping_error,
        )
        from core.metrics import normalize_counts

        qc = qasm2_loads(circuit.to_qasm())
        if qc.num_clbits == 0:
            qc.measure_all()
        nm = NoiseModel()
        if noise_config.bit_flip_prob > 0:
            bf = pauli_error([("X", noise_config.bit_flip_prob), ("I", 1 - noise_config.bit_flip_prob)])
            nm.add_all_qubit_quantum_error(bf, ["h", "x", "y", "z", "rx", "ry", "rz", "sx"])
        if noise_config.phase_flip_prob > 0:
            pf = pauli_error([("Z", noise_config.phase_flip_prob), ("I", 1 - noise_config.phase_flip_prob)])
            nm.add_all_qubit_quantum_error(pf, ["h", "x", "y", "z", "rx", "ry", "rz", "sx"])
        if noise_config.single_qubit_depolarizing > 0:
            nm.add_all_qubit_quantum_error(depolarizing_error(noise_config.single_qubit_depolarizing, 1), ["h", "x", "y", "z", "rx", "ry", "rz", "sx"])
        if noise_config.two_qubit_depolarizing > 0:
            nm.add_all_qubit_quantum_error(depolarizing_error(noise_config.two_qubit_depolarizing, 2), ["cx", "cz", "swap"])
        if noise_config.amplitude_damping_gamma > 0:
            nm.add_all_qubit_quantum_error(amplitude_damping_error(noise_config.amplitude_damping_gamma), ["h", "x", "y", "z", "rx", "ry", "rz", "sx"])
        if noise_config.phase_damping_gamma > 0:
            nm.add_all_qubit_quantum_error(phase_damping_error(noise_config.phase_damping_gamma), ["h", "x", "y", "z", "rx", "ry", "rz", "sx"])
        if noise_config.measurement_error_prob > 0:
            p = noise_config.measurement_error_prob
            nm.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))

        sim = AerSimulator(noise_model=nm)
        t0 = time.perf_counter()
        counts = {str(k): int(v) for k, v in sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts().items()}
        return SimulationResult(
            counts=counts,
            probabilities=normalize_counts(counts),
            shots=shots,
            seed=seed,
            backend_name="qiskit_aer_noisy",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            is_noisy=True,
        )
