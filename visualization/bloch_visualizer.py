"""3D Interactive Plotly Bloch Sphere visualizer for pure and noise-mixed single-qubit states."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cirq
import numpy as np
import plotly.graph_objects as go

from config.experiment_config import NoiseConfig
from core.circuit_parser import sorted_qubits, strip_measurements
from core.custom_statevector_engine import (
    X2,
    Y2,
    Z2,
    TensorEngine,
    cirq_to_simple_circuit,
    single_qubit_bloch_vector,
)
from core.noise_engine import inject_noise


def compute_bloch_vectors_for_circuit(
    circuit: cirq.Circuit,
    noise_config: Optional[NoiseConfig] = None,
) -> List[Dict[str, float | int]]:
    """Compute ideal (and optionally density-matrix noisy) Bloch vectors (x, y, z, radius) per qubit."""
    qubits = sorted_qubits(circuit)
    n = len(qubits)
    body = strip_measurements(circuit)

    # Ideal statevector via our pure-NumPy TensorEngine
    psi_ideal = TensorEngine().simulate(cirq_to_simple_circuit(body))

    rho_noisy = None
    if noise_config is not None and noise_config.effective_intensity() > 0.0:
        noisy_body = strip_measurements(inject_noise(body, noise_config))
        dm_res = cirq.DensityMatrixSimulator(dtype=np.complex128).simulate(noisy_body, qubit_order=qubits)
        rho_noisy = dm_res.final_density_matrix

    out: List[Dict[str, float | int]] = []
    for qi in range(n):
        xi, yi, zi = single_qubit_bloch_vector(psi_ideal, n, qi)
        ri = float(np.sqrt(xi * xi + yi * yi + zi * zi))
        row: Dict[str, float | int] = {
            "qubit": qi,
            "ideal_x": xi,
            "ideal_y": yi,
            "ideal_z": zi,
            "ideal_purity_radius": ri,
        }
        if rho_noisy is not None:
            rho_t = rho_noisy.reshape((2,) * (2 * n))
            # Trace out all qubits except qi
            axes_a = [k for k in range(n) if k != qi]
            axes_b = [n + k for k in range(n) if k != qi]
            rho_q = np.trace(rho_t, axis1=axes_a[0], axis2=axes_b[0]) if axes_a else rho_t
            # General multi-qubit partial trace via einsum
            # Index labels: 0..n-1 for bra, n..2n-1 for ket
            in_idx = list(range(2 * n))
            for k in axes_a:
                in_idx[n + k] = k
            rho_q = np.einsum(rho_t, in_idx, [qi, n + qi])
            xn = float(np.real(np.trace(rho_q @ X2)))
            yn = float(np.real(np.trace(rho_q @ Y2)))
            zn = float(np.real(np.trace(rho_q @ Z2)))
            rn = float(np.sqrt(xn * xn + yn * yn + zn * zn))
            row.update(
                {
                    "noisy_x": xn,
                    "noisy_y": yn,
                    "noisy_z": zn,
                    "noisy_purity_radius": rn,
                }
            )
        out.append(row)
    return out


def plot_bloch_sphere_plotly(
    ideal_vec: Tuple[float, float, float],
    noisy_vec: Optional[Tuple[float, float, float]] = None,
    qubit_idx: int = 0,
) -> go.Figure:
    """Render an interactive dark-theme 3D Bloch sphere showing ideal vs noisy state shrinking."""
    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 24)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))

    fig = go.Figure()
    # Translucent wireframe sphere
    fig.add_trace(
        go.Surface(
            x=xs, y=ys, z=zs,
            opacity=0.14,
            showscale=False,
            colorscale=[[0, "#1e293b"], [1, "#00d4ff"]],
            hoverinfo="skip",
        )
    )
    # Axes
    for ax_x, ax_y, ax_z, lbl in [
        ([-1.15, 1.15], [0, 0], [0, 0], "|+> / |-> (X)"),
        ([0, 0], [-1.15, 1.15], [0, 0], "|+i> / |-i> (Y)"),
        ([0, 0], [0, 0], [-1.15, 1.15], "|0> / |1> (Z)"),
    ]:
        fig.add_trace(
            go.Scatter3d(
                x=ax_x, y=ax_y, z=ax_z, mode="lines",
                line=dict(color="#475569", width=2),
                name=lbl, showlegend=False, hoverinfo="skip",
            )
        )

    # Pole labels
    fig.add_trace(
        go.Scatter3d(
            x=[0, 0, 1.25, 0], y=[0, 0, 0, 1.25], z=[1.22, -1.22, 0, 0],
            mode="text", text=["|0>", "|1>", "|+>", "|+i>"],
            textfont=dict(color="#94a3b8", size=12),
            showlegend=False, hoverinfo="skip",
        )
    )

    # Ideal vector
    ix, iy, iz = ideal_vec
    fig.add_trace(
        go.Scatter3d(
            x=[0, ix], y=[0, iy], z=[0, iz],
            mode="lines+markers",
            line=dict(color="#00d4ff", width=6),
            marker=dict(size=[2, 8], color="#00d4ff"),
            name=f"Ideal q{qubit_idx} ({ix:.2f}, {iy:.2f}, {iz:.2f})",
        )
    )

    if noisy_vec is not None:
        nx_, ny_, nz_ = noisy_vec
        fig.add_trace(
            go.Scatter3d(
                x=[0, nx_], y=[0, ny_], z=[0, nz_],
                mode="lines+markers",
                line=dict(color="#ef4444", width=6),
                marker=dict(size=[2, 8], color="#ef4444"),
                name=f"Noisy q{qubit_idx} ({nx_:.2f}, {ny_:.2f}, {nz_:.2f})",
            )
        )

    fig.update_layout(
        title=dict(text=f"3D Bloch Sphere — Reduced State of q{qubit_idx}", font=dict(color="#e5edf7", size=14)),
        paper_bgcolor="#111827",
        font=dict(color="#e5edf7"),
        scene=dict(
            bgcolor="#0b0f17",
            xaxis=dict(visible=False, range=[-1.3, 1.3]),
            yaxis=dict(visible=False, range=[-1.3, 1.3]),
            zaxis=dict(visible=False, range=[-1.3, 1.3]),
            aspectmode="cube",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=0.01),
        height=390,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig
