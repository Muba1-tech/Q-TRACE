"""Settings & System Diagnostics dashboard view."""

from __future__ import annotations

import cirq
import mitiq
import pennylane as qml
import streamlit as st

from config.settings import get_settings
from core.backend_adapter import CirqLocalBackend, OptionalQiskitBackend


def render_settings() -> None:
    st.markdown("## Platform Settings & Environment Diagnostics")
    settings = get_settings()
    qiskit_adapter = OptionalQiskitBackend()

    c1, c2 = st.columns(2)
    c1.markdown("### Safety & Resource Boundaries")
    c1.json(
        {
            "app_name": settings.app_name,
            "version": settings.version,
            "max_statevector_density_qubits": settings.max_qubits,
            "max_clifford_stabilizer_qubits": 60,
            "max_equivalence_qubits": settings.max_equivalence_qubits,
            "max_gates": settings.max_gates,
            "shots_bounds": [settings.min_shots, settings.max_shots],
            "equivalence_tolerance": settings.equivalence_tolerance,
            "significance_alpha": settings.significance_alpha,
            "database_path": str(settings.db_path),
        }
    )
    c2.markdown("### Quantum Backend & Library Stack")
    c2.json(
        {
            "primary_backend": CirqLocalBackend().backend_id,
            "optional_qiskit_adapter": qiskit_adapter.status_report(),
            "cirq_version": cirq.__version__,
            "pennylane_version": qml.__version__,
            "mitiq_version": mitiq.__version__,
            "streamlit_version": st.__version__,
            "custom_numpy_tensor_engine": "active (O(2^n) complex128)",
            "offline_mode": True,
            "paid_apis_used": False,
        }
    )
