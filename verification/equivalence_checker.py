"""Independent quantum circuit semantic equivalence verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import cirq
import numpy as np

from config.settings import get_settings
from core.circuit_parser import get_measured_qubits, sorted_qubits, strip_measurements


@dataclass
class EquivalenceResult:
    passed: bool
    process_fidelity: float
    statevector_fidelity_zero: float
    statevector_fidelity_plus: float
    ideal_tv_difference: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "process_fidelity": self.process_fidelity,
            "statevector_fidelity_zero": self.statevector_fidelity_zero,
            "statevector_fidelity_plus": self.statevector_fidelity_plus,
            "ideal_tv_difference": self.ideal_tv_difference,
            "reason": self.reason,
        }


class EquivalenceChecker:
    """Validates exact unitary and statevector equivalence between original and candidate circuits."""

    def __init__(self, tolerance: Optional[float] = None) -> None:
        settings = get_settings()
        self.tolerance = settings.equivalence_tolerance if tolerance is None else float(tolerance)
        self.max_qubits = settings.max_equivalence_qubits

    def verify(
        self,
        original_circuit: cirq.Circuit,
        candidate_circuit: cirq.Circuit,
    ) -> EquivalenceResult:
        q_orig = sorted_qubits(original_circuit)
        q_cand = sorted_qubits(candidate_circuit)
        if q_orig != q_cand:
            return EquivalenceResult(
                passed=False,
                process_fidelity=0.0,
                statevector_fidelity_zero=0.0,
                statevector_fidelity_plus=0.0,
                ideal_tv_difference=1.0,
                reason=f"Qubit register mismatch: {q_orig} vs {q_cand}.",
            )

        m_orig = get_measured_qubits(original_circuit)
        m_cand = get_measured_qubits(candidate_circuit)
        if m_orig != m_cand:
            return EquivalenceResult(
                passed=False,
                process_fidelity=0.0,
                statevector_fidelity_zero=0.0,
                statevector_fidelity_plus=0.0,
                ideal_tv_difference=1.0,
                reason=f"Measured qubit set mismatch: {m_orig} vs {m_cand}.",
            )

        n = len(q_orig)
        if n > self.max_qubits:
            return EquivalenceResult(
                passed=False,
                process_fidelity=0.0,
                statevector_fidelity_zero=0.0,
                statevector_fidelity_plus=0.0,
                ideal_tv_difference=1.0,
                reason=f"Qubit count ({n}) exceeds exact equivalence limit ({self.max_qubits}).",
            )

        body_orig = strip_measurements(original_circuit)
        body_cand = strip_measurements(candidate_circuit)

        try:
            u_orig = body_orig.unitary(qubit_order=q_orig)
            u_cand = body_cand.unitary(qubit_order=q_orig)
        except Exception as exc:
            return EquivalenceResult(
                passed=False,
                process_fidelity=0.0,
                statevector_fidelity_zero=0.0,
                statevector_fidelity_plus=0.0,
                ideal_tv_difference=1.0,
                reason=f"Unitary extraction failed: {exc}",
            )

        dim = float(2**n)
        overlap = np.trace(u_orig.conj().T @ u_cand)
        proc_fidelity = float(min(1.0, (abs(overlap) ** 2) / (dim * dim)))

        # Double-precision statevector check on |0...0> and |+...+>
        sim = cirq.Simulator(dtype=np.complex128)
        sv_orig_0 = sim.simulate(body_orig, qubit_order=q_orig).final_state_vector
        sv_cand_0 = sim.simulate(body_cand, qubit_order=q_orig).final_state_vector
        sv_fid_0 = float(min(1.0, abs(np.vdot(sv_orig_0, sv_cand_0)) ** 2))

        plus_prep = cirq.Circuit(cirq.H.on_each(*q_orig))
        sv_orig_p = sim.simulate(plus_prep + body_orig, qubit_order=q_orig).final_state_vector
        sv_cand_p = sim.simulate(plus_prep + body_cand, qubit_order=q_orig).final_state_vector
        sv_fid_p = float(min(1.0, abs(np.vdot(sv_orig_p, sv_cand_p)) ** 2))

        # Exact computational-basis distribution difference on |0...0>
        p0 = np.abs(sv_orig_0) ** 2
        p1 = np.abs(sv_cand_0) ** 2
        ideal_tv = float(0.5 * np.sum(np.abs(p0 - p1)))

        passed = (
            (1.0 - proc_fidelity) <= self.tolerance
            and (1.0 - sv_fid_0) <= self.tolerance
            and (1.0 - sv_fid_p) <= self.tolerance
            and ideal_tv <= 1e-6
        )
        reason = (
            "Exact unitary and multi-state statevector equivalence verified."
            if passed
            else f"Unitary/statevector divergence exceeds tolerance {self.tolerance:.1e} "
                 f"(F_proc={proc_fidelity:.8f}, F_0={sv_fid_0:.8f})."
        )
        return EquivalenceResult(
            passed=passed,
            process_fidelity=proc_fidelity,
            statevector_fidelity_zero=sv_fid_0,
            statevector_fidelity_plus=sv_fid_p,
            ideal_tv_difference=ideal_tv,
            reason=reason,
        )
