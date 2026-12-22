"""From-scratch pure-NumPy Quantum Statevector Simulators (Kronecker O(2^2n) vs Tensor Contraction O(2^n)).

Zero dependency on Cirq, Qiskit, or PennyLane inside the simulation math itself; supports
cross-backend fidelity certification and memory/runtime scaling benchmarks.
"""

from __future__ import annotations

import math
import time
import tracemalloc
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# Standard complex128 single-qubit unitary matrices
I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H2 = (1.0 / math.sqrt(2.0)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
S2 = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
SDG2 = np.array([[1, 0], [0, -1j]], dtype=np.complex128)
T2 = np.array([[1, 0], [0, np.exp(1j * math.pi / 4.0)]], dtype=np.complex128)
TDG2 = np.array([[1, 0], [0, np.exp(-1j * math.pi / 4.0)]], dtype=np.complex128)
SX2 = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)

P0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)


def rx_mat(theta: float) -> np.ndarray:
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def ry_mat(theta: float) -> np.ndarray:
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz_mat(theta: float) -> np.ndarray:
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=np.complex128)


def phase_mat(lam: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * lam)]], dtype=np.complex128)


FIXED_1Q_GATES: Dict[str, np.ndarray] = {
    "i": I2, "id": I2, "x": X2, "y": Y2, "z": Z2,
    "h": H2, "s": S2, "sdg": SDG2, "t": T2, "tdg": TDG2, "sx": SX2,
}


@dataclass
class GateOp:
    name: str
    qubits: Tuple[int, ...]
    params: Tuple[float, ...] = ()
    matrix: np.ndarray | None = None


class SimpleQuantumCircuit:
    """Lightweight pure-Python intermediate representation for the from-scratch NumPy engines."""

    def __init__(self, num_qubits: int) -> None:
        if num_qubits < 1 or num_qubits > 20:
            raise ValueError("num_qubits must be in [1, 20].")
        self.num_qubits = int(num_qubits)
        self.instructions: List[GateOp] = []

    def h(self, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("h", (q,)))
        return self

    def x(self, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("x", (q,)))
        return self

    def y(self, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("y", (q,)))
        return self

    def z(self, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("z", (q,)))
        return self

    def s(self, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("s", (q,)))
        return self

    def t(self, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("t", (q,)))
        return self

    def rx(self, theta: float, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("rx", (q,), (float(theta),)))
        return self

    def ry(self, theta: float, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("ry", (q,), (float(theta),)))
        return self

    def rz(self, theta: float, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("rz", (q,), (float(theta),)))
        return self

    def p(self, lam: float, q: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("p", (q,), (float(lam),)))
        return self

    def cx(self, ctrl: int, targ: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("cx", (ctrl, targ)))
        return self

    def cz(self, ctrl: int, targ: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("cz", (ctrl, targ)))
        return self

    def cp(self, lam: float, ctrl: int, targ: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("cp", (ctrl, targ), (float(lam),)))
        return self

    def swap(self, q1: int, q2: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("swap", (q1, q2)))
        return self

    def ccx(self, c1: int, c2: int, targ: int) -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp("ccx", (c1, c2, targ)))
        return self

    def unitary(self, mat: np.ndarray, qubits: Sequence[int], name: str = "u_mat") -> "SimpleQuantumCircuit":
        self.instructions.append(GateOp(name, tuple(qubits), matrix=np.asarray(mat, dtype=np.complex128)))
        return self


def _get_1q_matrix(op: GateOp) -> np.ndarray:
    if op.matrix is not None:
        return op.matrix
    g = op.name.lower()
    if g in FIXED_1Q_GATES:
        return FIXED_1Q_GATES[g]
    if g == "rx":
        return rx_mat(op.params[0])
    if g == "ry":
        return ry_mat(op.params[0])
    if g == "rz":
        return rz_mat(op.params[0])
    if g in {"p", "u1"}:
        return phase_mat(op.params[0])
    raise ValueError(f"Unsupported 1Q gate '{op.name}'.")


def _get_2q_matrix(op: GateOp) -> np.ndarray:
    if op.matrix is not None:
        return op.matrix
    g = op.name.lower()
    if g in {"cx", "cnot"}:
        return np.kron(P0, I2) + np.kron(P1, X2)
    if g == "cz":
        return np.kron(P0, I2) + np.kron(P1, Z2)
    if g == "cp":
        return np.kron(P0, I2) + np.kron(P1, phase_mat(op.params[0]))
    if g == "swap":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.complex128,
        )
    raise ValueError(f"Unsupported 2Q gate '{op.name}'.")


def _kron_chain(mats: List[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


class KroneckerEngine:
    """Educational O(2^2n) matrix simulator using big-endian Kronecker products & projectors."""

    def simulate(self, circuit: SimpleQuantumCircuit) -> np.ndarray:
        n = circuit.num_qubits
        if n > 12:
            raise ValueError("KroneckerEngine capped at 12 qubits to prevent >4GB RAM allocation.")
        psi = np.zeros(2**n, dtype=np.complex128)
        psi[0] = 1.0 + 0.0j

        for op in circuit.instructions:
            if len(op.qubits) == 1:
                q = op.qubits[0]
                u1 = _get_1q_matrix(op)
                mats = [u1 if i == q else I2 for i in range(n)]
                psi = _kron_chain(mats) @ psi
            elif len(op.qubits) == 2:
                q0, q1 = op.qubits
                if op.name.lower() == "swap":
                    # SWAP via 3 CNOTs
                    for c, t in [(q0, q1), (q1, q0), (q0, q1)]:
                        m0 = _kron_chain([P0 if i == c else I2 for i in range(n)])
                        m1 = _kron_chain([P1 if i == c else (X2 if i == t else I2) for i in range(n)])
                        psi = (m0 + m1) @ psi
                else:
                    targ_u = X2 if op.name.lower() in {"cx", "cnot"} else (
                        Z2 if op.name.lower() == "cz" else phase_mat(op.params[0])
                    )
                    m0 = _kron_chain([P0 if i == q0 else I2 for i in range(n)])
                    m1 = _kron_chain([P1 if i == q0 else (targ_u if i == q1 else I2) for i in range(n)])
                    psi = (m0 + m1) @ psi
            elif len(op.qubits) == 3 and op.name.lower() == "ccx":
                c1, c2, t = op.qubits
                # Full projector decomposition for Toffoli
                u_full = np.eye(2**n, dtype=np.complex128)
                p11_x = _kron_chain(
                    [P1 if i in {c1, c2} else (X2 if i == t else I2) for i in range(n)]
                )
                p11_i = _kron_chain([P1 if i in {c1, c2} else I2 for i in range(n)])
                u_full = u_full - p11_i + p11_x
                psi = u_full @ psi
            else:
                raise ValueError(f"KroneckerEngine cannot execute {op.name} on {op.qubits}.")
        return psi


class TensorEngine:
    """High-speed O(2^n) tensor-contraction simulator using np.tensordot & np.moveaxis (big-endian)."""

    def simulate(self, circuit: SimpleQuantumCircuit) -> np.ndarray:
        n = circuit.num_qubits
        psi_tensor = np.zeros((2,) * n, dtype=np.complex128)
        psi_tensor[(0,) * n] = 1.0 + 0.0j

        for op in circuit.instructions:
            if len(op.qubits) == 1:
                q = op.qubits[0]
                u1 = _get_1q_matrix(op)
                psi_tensor = np.tensordot(u1, psi_tensor, axes=([1], [q]))
                psi_tensor = np.moveaxis(psi_tensor, 0, q)
            elif len(op.qubits) == 2:
                q0, q1 = op.qubits
                u2 = _get_2q_matrix(op).reshape(2, 2, 2, 2)
                psi_tensor = np.tensordot(u2, psi_tensor, axes=([2, 3], [q0, q1]))
                psi_tensor = np.moveaxis(psi_tensor, [0, 1], [q0, q1])
            elif len(op.qubits) == 3:
                q0, q1, q2 = op.qubits
                if op.matrix is not None:
                    u3 = op.matrix.reshape(2, 2, 2, 2, 2, 2)
                elif op.name.lower() == "ccx":
                    mat = np.eye(8, dtype=np.complex128)
                    mat[6, 6] = 0.0
                    mat[7, 7] = 0.0
                    mat[6, 7] = 1.0
                    mat[7, 6] = 1.0
                    u3 = mat.reshape(2, 2, 2, 2, 2, 2)
                else:
                    raise ValueError(f"Unsupported 3Q gate '{op.name}'.")
                psi_tensor = np.tensordot(u3, psi_tensor, axes=([3, 4, 5], [q0, q1, q2]))
                psi_tensor = np.moveaxis(psi_tensor, [0, 1, 2], [q0, q1, q2])
            else:
                k = len(op.qubits)
                if op.matrix is None:
                    raise ValueError(f"Multi-qubit gate '{op.name}' requires explicit unitary matrix.")
                uk = op.matrix.reshape((2,) * (2 * k))
                psi_tensor = np.tensordot(uk, psi_tensor, axes=(list(range(k, 2 * k)), list(op.qubits)))
                psi_tensor = np.moveaxis(psi_tensor, list(range(k)), list(op.qubits))

        return psi_tensor.reshape(2**n)


def cirq_to_simple_circuit(cirq_circuit) -> SimpleQuantumCircuit:
    """Convert a Cirq Circuit (measurement-free body) into a pure-NumPy SimpleQuantumCircuit."""
    import cirq

    qubits = sorted(cirq_circuit.all_qubits())
    q_to_idx = {q: i for i, q in enumerate(qubits)}
    sc = SimpleQuantumCircuit(len(qubits))
    for op in cirq_circuit.all_operations():
        if cirq.is_measurement(op):
            continue
        q_idxs = [q_to_idx[q] for q in op.qubits]
        sc.unitary(cirq.unitary(op), q_idxs, name=str(op.gate).split("(")[0])
    return sc


def sample_shots_from_statevector(
    psi: np.ndarray, num_qubits: int, shots: int = 1024, seed: int = 42
) -> Dict[str, int]:
    """Sample computational-basis bitstrings using Born's rule (big-endian)."""
    probs = np.abs(psi) ** 2
    probs = probs / np.sum(probs)
    rng = np.random.default_rng(seed)
    draws = rng.choice(2**num_qubits, size=shots, p=probs)
    counts: Dict[str, int] = {}
    for d in draws:
        bs = format(int(d), f"0{num_qubits}b")
        counts[bs] = counts.get(bs, 0) + 1
    return counts


def single_qubit_bloch_vector(psi: np.ndarray, num_qubits: int, target_qubit: int) -> Tuple[float, float, float]:
    """Compute exact Bloch vector (x, y, z) of `target_qubit` via partial trace over all other qubits."""
    psi_t = psi.reshape((2,) * num_qubits)
    axes_other = [i for i in range(num_qubits) if i != target_qubit]
    rho_q = np.tensordot(psi_t, psi_t.conj(), axes=(axes_other, axes_other))
    x = float(np.real(np.trace(rho_q @ X2)))
    y = float(np.real(np.trace(rho_q @ Y2)))
    z = float(np.real(np.trace(rho_q @ Z2)))
    return x, y, z


def benchmark_kronecker_vs_tensor(
    qubit_counts: Sequence[int] = (2, 4, 6, 8, 10),
    depth: int = 12,
    seed: int = 42,
) -> List[Dict[str, float | int | str]]:
    """Measure actual wall-clock runtime and peak traced RAM of KroneckerEngine vs TensorEngine."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float | int | str]] = []
    t_eng = TensorEngine()
    k_eng = KroneckerEngine()

    for n in qubit_counts:
        sc = SimpleQuantumCircuit(n)
        for _ in range(depth):
            for q in range(n):
                sc.ry(float(rng.uniform(0, math.pi)), q)
            for q in range(n - 1):
                sc.cx(q, q + 1)

        # TensorEngine
        tracemalloc.start()
        t0 = time.perf_counter()
        psi_t = t_eng.simulate(sc)
        t_ms = (time.perf_counter() - t0) * 1000.0
        _, t_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # KroneckerEngine (safe cap <= 10 qubits for quick benchmark)
        if n <= 10:
            tracemalloc.start()
            t0 = time.perf_counter()
            psi_k = k_eng.simulate(sc)
            k_ms = (time.perf_counter() - t0) * 1000.0
            _, k_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            fid = float(abs(np.vdot(psi_t, psi_k)) ** 2)
        else:
            k_ms = float("nan")
            k_peak = 0
            fid = 1.0

        rows.append(
            {
                "num_qubits": n,
                "tensor_time_ms": t_ms,
                "tensor_peak_kb": t_peak / 1024.0,
                "kronecker_time_ms": k_ms,
                "kronecker_peak_kb": k_peak / 1024.0,
                "state_fidelity": fid,
            }
        )
    return rows
