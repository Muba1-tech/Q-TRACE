"""Quantum Machine Learning Classifier Reliability Benchmark (Quantum Kernel SVM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import cirq
import numpy as np
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from config.experiment_config import NoiseConfig
from core.custom_statevector_engine import SimpleQuantumCircuit, TensorEngine
from core.metrics import normalize_counts
from core.noise_engine import inject_noise
from core.quantum_simulator import QuantumSimulator
from mitigation.measurement_mitigation import _project_to_simplex, calibrate_readout_tensored


@dataclass
class QMLBenchmarkResult:
    ideal_train_acc: float
    ideal_test_acc: float
    noisy_train_acc: float
    noisy_test_acc: float
    mitigated_train_acc: float
    mitigated_test_acc: float
    kernel_mae_noisy: float
    kernel_mae_mitigated: float
    n_train: int
    n_test: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ideal_train_acc": self.ideal_train_acc,
            "ideal_test_acc": self.ideal_test_acc,
            "noisy_train_acc": self.noisy_train_acc,
            "noisy_test_acc": self.noisy_test_acc,
            "mitigated_train_acc": self.mitigated_train_acc,
            "mitigated_test_acc": self.mitigated_test_acc,
            "kernel_mae_noisy": self.kernel_mae_noisy,
            "kernel_mae_mitigated": self.kernel_mae_mitigated,
            "n_train": self.n_train,
            "n_test": self.n_test,
        }


def _zz_feature_map_ops(q0: cirq.Qid, q1: cirq.Qid, x: np.ndarray) -> list[cirq.Operation]:
    ent = 2.0 * (np.pi - x[0]) * (np.pi - x[1])
    return [
        cirq.H(q0),
        cirq.H(q1),
        cirq.rz(2.0 * float(x[0]))(q0),
        cirq.rz(2.0 * float(x[1]))(q1),
        cirq.CNOT(q0, q1),
        cirq.rz(float(ent))(q1),
        cirq.CNOT(q0, q1),
    ]


def _ideal_feature_state(x: np.ndarray, engine: TensorEngine) -> np.ndarray:
    sc = SimpleQuantumCircuit(2)
    sc.h(0).h(1).rz(2.0 * float(x[0]), 0).rz(2.0 * float(x[1]), 1)
    sc.cx(0, 1).rz(float(2.0 * (np.pi - x[0]) * (np.pi - x[1])), 1).cx(0, 1)
    return engine.simulate(sc)


def run_quantum_kernel_reliability_benchmark(
    noise_config: NoiseConfig,
    n_samples: int = 30,
    shots_per_entry: int = 256,
    seed: int = 42,
) -> QMLBenchmarkResult:
    """Compare Ideal vs Noisy vs Readout-Mitigated Quantum Kernel SVM on non-linear Moons data."""
    X, y = make_moons(n_samples=n_samples, noise=0.12, random_state=seed)
    X = MinMaxScaler(feature_range=(0.0, np.pi)).fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.33, random_state=seed, stratify=y)

    t_eng = TensorEngine()
    tr_states = np.stack([_ideal_feature_state(x, t_eng) for x in X_tr])
    te_states = np.stack([_ideal_feature_state(x, t_eng) for x in X_te])

    # Ideal Gram matrices
    k_tr_ideal = np.abs(tr_states @ tr_states.conj().T) ** 2
    k_te_ideal = np.abs(te_states @ tr_states.conj().T) ** 2

    # Calibrate 2-qubit readout confusion matrix ONCE for fast Gram matrix mitigation
    sim_helper = QuantumSimulator()
    cal_mat, _, _ = calibrate_readout_tensored(
        num_measured_qubits=2,
        noise_config=noise_config,
        simulator=sim_helper,
        calibration_shots=1024,
        seed=seed,
    )
    reg = 1e-4 * np.eye(4)
    cal_inv_proj = np.linalg.inv(cal_mat.T @ cal_mat + reg) @ cal_mat.T

    # Noisy & Mitigated Gram matrices via U^\dagger(x_j) U(x_i) |00> overlap circuit
    q = cirq.LineQubit.range(2)
    dm_sim = cirq.DensityMatrixSimulator(seed=seed)

    def _eval_noisy_gram(A: np.ndarray, B: np.ndarray, symmetric: bool) -> tuple[np.ndarray, np.ndarray]:
        m_a, m_b = len(A), len(B)
        gram_no = np.eye(m_a, m_b, dtype=float) if symmetric else np.zeros((m_a, m_b), dtype=float)
        gram_mit = gram_no.copy()

        for i in range(m_a):
            j_start = i + 1 if symmetric else 0
            for j in range(j_start, m_b):
                fwd = cirq.Circuit(_zz_feature_map_ops(q[0], q[1], A[i]))
                inv = cirq.inverse(cirq.Circuit(_zz_feature_map_ops(q[0], q[1], B[j])))
                full = fwd + inv + cirq.Circuit(cirq.measure(*q, key="m"))
                noisy_c = inject_noise(full, noise_config)
                res = dm_sim.run(noisy_c, repetitions=shots_per_entry)
                rows = res.measurements["m"]
                counts: Dict[str, int] = {}
                for r in rows:
                    bs = f"{int(r[0])}{int(r[1])}"
                    counts[bs] = counts.get(bs, 0) + 1
                p00_no = counts.get("00", 0) / shots_per_entry
                p_n = normalize_counts(counts)
                y_vec = np.array([p_n.get(bs, 0.0) for bs in ("00", "01", "10", "11")], dtype=float)
                x_proj = _project_to_simplex(cal_inv_proj @ y_vec)
                p00_mit = float(x_proj[0])
                gram_no[i, j] = p00_no
                gram_mit[i, j] = p00_mit
                if symmetric:
                    gram_no[j, i] = p00_no
                    gram_mit[j, i] = p00_mit
        return gram_no, gram_mit

    k_tr_no, k_tr_mit = _eval_noisy_gram(X_tr, X_tr, symmetric=True)
    k_te_no, k_te_mit = _eval_noisy_gram(X_te, X_tr, symmetric=False)

    # Ensure PSD projection for noisy/mitigated training kernels
    def _nearest_psd(mat: np.ndarray) -> np.ndarray:
        vals, vecs = np.linalg.eigh(0.5 * (mat + mat.T))
        vals = np.maximum(vals, 1e-6)
        return (vecs * vals) @ vecs.T

    clf_id = SVC(kernel="precomputed").fit(k_tr_ideal, y_tr)
    clf_no = SVC(kernel="precomputed").fit(_nearest_psd(k_tr_no), y_tr)
    clf_mit = SVC(kernel="precomputed").fit(_nearest_psd(k_tr_mit), y_tr)

    return QMLBenchmarkResult(
        ideal_train_acc=float(accuracy_score(y_tr, clf_id.predict(k_tr_ideal))),
        ideal_test_acc=float(accuracy_score(y_te, clf_id.predict(k_te_ideal))),
        noisy_train_acc=float(accuracy_score(y_tr, clf_no.predict(k_tr_no))),
        noisy_test_acc=float(accuracy_score(y_te, clf_no.predict(k_te_no))),
        mitigated_train_acc=float(accuracy_score(y_tr, clf_mit.predict(k_tr_mit))),
        mitigated_test_acc=float(accuracy_score(y_te, clf_mit.predict(k_te_mit))),
        kernel_mae_noisy=float(np.mean(np.abs(k_te_ideal - k_te_no))),
        kernel_mae_mitigated=float(np.mean(np.abs(k_te_ideal - k_te_mit))),
        n_train=len(X_tr),
        n_test=len(X_te),
    )
