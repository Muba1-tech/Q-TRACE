"""Interactive Plotly & Matplotlib quantum circuit diagram visualizers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cirq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import plotly.graph_objects as go

from core.circuit_analyzer import _op_name
from core.circuit_parser import sorted_qubits


DARK_BG = "#0b0f17"
SURFACE = "#111827"
GRID = "#1e293b"
TEXT = "#e5edf7"
CYAN = "#00d4ff"
BLUE = "#3b82f6"
PURPLE = "#8b5cf6"
AMBER = "#f59e0b"


def plot_circuit_plotly(circuit: cirq.Circuit, title: str = "Quantum Circuit Structure") -> go.Figure:
    """Render an interactive dark-theme quantum circuit diagram using Plotly shapes & annotations."""
    qubits = sorted_qubits(circuit)
    n = len(qubits)
    q_to_idx = {q: i for i, q in enumerate(qubits)}
    num_moments = max(1, len(circuit.moments))

    fig = go.Figure()

    # Horizontal qubit wires
    for i in range(n):
        y = n - 1 - i
        fig.add_shape(
            type="line",
            x0=-0.5,
            x1=num_moments - 0.3,
            y0=y,
            y1=y,
            line=dict(color="#475569", width=2),
        )
        fig.add_annotation(
            x=-0.65,
            y=y,
            text=f"q{i}",
            showarrow=False,
            font=dict(color=CYAN, size=13, family="monospace"),
            xanchor="right",
        )

    for m_idx, moment in enumerate(circuit.moments):
        for op in moment.operations:
            qs = [q_to_idx[q] for q in op.qubits]
            ys = [n - 1 - qi for qi in qs]
            gname = _op_name(op).upper()

            if cirq.is_measurement(op):
                for y in ys:
                    fig.add_shape(
                        type="rect",
                        x0=m_idx - 0.32,
                        x1=m_idx + 0.32,
                        y0=y - 0.30,
                        y1=y + 0.30,
                        fillcolor="#1e293b",
                        line=dict(color=AMBER, width=1.8),
                    )
                    fig.add_annotation(
                        x=m_idx, y=y, text="M", showarrow=False,
                        font=dict(color=AMBER, size=12, family="monospace"),
                    )
            elif len(qs) == 1:
                y = ys[0]
                fig.add_shape(
                    type="rect",
                    x0=m_idx - 0.32,
                    x1=m_idx + 0.32,
                    y0=y - 0.30,
                    y1=y + 0.30,
                    fillcolor="#16253b",
                    line=dict(color=CYAN, width=1.8),
                )
                fig.add_annotation(
                    x=m_idx, y=y, text=gname[:6], showarrow=False,
                    font=dict(color=TEXT, size=11, family="monospace"),
                )
            else:
                # Multi-qubit entangling vertical link + endpoint markers
                fig.add_shape(
                    type="line",
                    x0=m_idx, x1=m_idx,
                    y0=min(ys), y1=max(ys),
                    line=dict(color=PURPLE, width=2.5),
                )
                for k, y in enumerate(ys):
                    is_ctrl = (gname in {"CX", "CNOT", "CZ", "CP", "CCX", "CCZ"} and k < len(ys) - 1)
                    fig.add_trace(
                        go.Scatter(
                            x=[m_idx],
                            y=[y],
                            mode="markers+text",
                            marker=dict(
                                size=18 if not is_ctrl else 11,
                                color=PURPLE if is_ctrl else "#1e1b4b",
                                line=dict(color=PURPLE, width=2),
                            ),
                            text=["" if is_ctrl else gname[:4]],
                            textposition="middle center",
                            textfont=dict(color=TEXT, size=10),
                            hovertext=f"{gname} on qubits {qs} (moment {m_idx})",
                            hoverinfo="text",
                            showlegend=False,
                        )
                    )

    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=15)),
        plot_bgcolor=DARK_BG,
        paper_bgcolor=SURFACE,
        xaxis=dict(
            showgrid=True,
            gridcolor=GRID,
            zeroline=False,
            tickmode="linear",
            dtick=1,
            title=dict(text="Execution Moment", font=dict(color="#94a3b8")),
            tickfont=dict(color="#94a3b8"),
            range=[-1.1, num_moments - 0.1],
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-0.8, max(0.8, n - 0.2)],
        ),
        height=max(240, 85 * n + 90),
        margin=dict(l=40, r=20, t=45, b=40),
    )
    return fig


def save_circuit_matplotlib(circuit: cirq.Circuit, out_path: Path, title: str = "Circuit") -> Path:
    """Export a clean dark-theme circuit diagram PNG for PDF report embedding."""
    qubits = sorted_qubits(circuit)
    n = len(qubits)
    q_to_idx = {q: i for i, q in enumerate(qubits)}
    num_moments = max(1, len(circuit.moments))

    fig, ax = plt.subplots(figsize=(max(6.5, num_moments * 0.85), max(2.2, n * 0.75)))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    for i in range(n):
        y = n - 1 - i
        ax.plot([-0.4, num_moments - 0.3], [y, y], color="#475569", lw=1.6, zorder=1)
        ax.text(-0.55, y, f"q{i}", color=CYAN, fontsize=10, ha="right", va="center", family="monospace")

    for m_idx, moment in enumerate(circuit.moments):
        for op in moment.operations:
            qs = [q_to_idx[q] for q in op.qubits]
            ys = [n - 1 - qi for qi in qs]
            gname = _op_name(op).upper()
            if cirq.is_measurement(op):
                for y in ys:
                    rect = patches.FancyBboxPatch(
                        (m_idx - 0.28, y - 0.25), 0.56, 0.50,
                        boxstyle="round,pad=0.04", facecolor="#1e293b", edgecolor=AMBER, lw=1.4, zorder=3
                    )
                    ax.add_patch(rect)
                    ax.text(m_idx, y, "M", color=AMBER, fontsize=9, ha="center", va="center", zorder=4)
            elif len(qs) == 1:
                y = ys[0]
                rect = patches.FancyBboxPatch(
                    (m_idx - 0.28, y - 0.25), 0.56, 0.50,
                    boxstyle="round,pad=0.04", facecolor="#16253b", edgecolor=CYAN, lw=1.4, zorder=3
                )
                ax.add_patch(rect)
                ax.text(m_idx, y, gname[:6], color=TEXT, fontsize=8.5, ha="center", va="center", zorder=4)
            else:
                ax.plot([m_idx, m_idx], [min(ys), max(ys)], color=PURPLE, lw=2.0, zorder=2)
                for k, y in enumerate(ys):
                    is_ctrl = (gname in {"CX", "CNOT", "CZ", "CP", "CCX", "CCZ"} and k < len(ys) - 1)
                    if is_ctrl:
                        ax.scatter([m_idx], [y], s=55, color=PURPLE, zorder=4)
                    else:
                        rect = patches.FancyBboxPatch(
                            (m_idx - 0.28, y - 0.25), 0.56, 0.50,
                            boxstyle="round,pad=0.04", facecolor="#1e1b4b", edgecolor=PURPLE, lw=1.4, zorder=3
                        )
                        ax.add_patch(rect)
                        ax.text(m_idx, y, gname[:4], color=TEXT, fontsize=8, ha="center", va="center", zorder=4)

    ax.set_xlim(-0.9, num_moments - 0.1)
    ax.set_ylim(-0.6, n - 0.4)
    ax.axis("off")
    ax.set_title(title, color=TEXT, fontsize=11, pad=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    return out_path


def plot_causal_circuit_heatmap_plotly(
    circuit: cirq.Circuit,
    gate_attributions: List[Dict],
    title: str = "Micro-CCQRE Gate-Level Causal Fault Heatmap",
) -> go.Figure:
    """Color each gate in the quantum circuit by its measured causal fault attribution (-ATE on TV)."""
    qubits = sorted_qubits(circuit)
    n = len(qubits)
    q_to_idx = {q: i for i, q in enumerate(qubits)}
    num_moments = max(1, len(circuit.moments))

    by_op = {int(a["op_index"]): a for a in gate_attributions}
    max_harm = max([max(0.0, -float(a["ate_tv"])) for a in gate_attributions] + [1e-6])

    fig = go.Figure()
    for i in range(n):
        y = n - 1 - i
        fig.add_shape(type="line", x0=-0.5, x1=num_moments - 0.3, y0=y, y1=y, line=dict(color="#475569", width=2))
        fig.add_annotation(
            x=-0.65, y=y, text=f"q{i}", showarrow=False,
            font=dict(color=CYAN, size=13, family="monospace"), xanchor="right",
        )

    def _heat_color(norm_score: float) -> str:
        if norm_score >= 0.70:
            return "#ef4444"  # crimson hotspot
        if norm_score >= 0.35:
            return "#f59e0b"  # amber moderate fault
        if norm_score >= 0.12:
            return "#3b82f6"  # blue mild fault
        return "#1e293b"      # slate benign

    op_counter = 0
    for m_idx, moment in enumerate(circuit.moments):
        for op in moment.operations:
            qs = [q_to_idx[q] for q in op.qubits]
            ys = [n - 1 - qi for qi in qs]
            gname = _op_name(op).upper()
            if cirq.is_measurement(op):
                for y in ys:
                    fig.add_shape(
                        type="rect", x0=m_idx - 0.32, x1=m_idx + 0.32, y0=y - 0.3, y1=y + 0.3,
                        fillcolor="#1e293b", line=dict(color=AMBER, width=1.6),
                    )
                    fig.add_annotation(x=m_idx, y=y, text="M", showarrow=False, font=dict(color=AMBER, size=11))
                continue

            info = by_op.get(op_counter)
            harm = max(0.0, -float(info["ate_tv"])) if info else 0.0
            norm = harm / max_harm
            col = _heat_color(norm)
            hover = (
                f"Op #{op_counter} {gname} on q{qs}<br>"
                f"Causal -ATE(TV): {harm:+.4f} ({(info['attribution_fraction']*100):.1f}% attr, p={info['p_value']:.4g})"
                if info
                else f"Op #{op_counter} {gname} on q{qs} (unprofiled)"
            )

            if len(qs) == 1:
                y = ys[0]
                fig.add_trace(
                    go.Scatter(
                        x=[m_idx], y=[y], mode="markers+text",
                        marker=dict(symbol="square", size=28, color=col, line=dict(color=TEXT, width=1.4)),
                        text=[gname[:5]], textposition="middle center",
                        textfont=dict(color=TEXT, size=10, family="monospace"),
                        hovertext=hover, hoverinfo="text", showlegend=False,
                    )
                )
            else:
                fig.add_shape(type="line", x0=m_idx, x1=m_idx, y0=min(ys), y1=max(ys), line=dict(color=col, width=3.0))
                for k, y in enumerate(ys):
                    fig.add_trace(
                        go.Scatter(
                            x=[m_idx], y=[y], mode="markers+text",
                            marker=dict(symbol="square", size=24, color=col, line=dict(color=TEXT, width=1.4)),
                            text=["•" if k < len(ys) - 1 else gname[:4]],
                            textposition="middle center",
                            textfont=dict(color=TEXT, size=11, family="monospace"),
                            hovertext=hover, hoverinfo="text", showlegend=False,
                        )
                    )
            op_counter += 1

    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=15)),
        plot_bgcolor=DARK_BG,
        paper_bgcolor=SURFACE,
        xaxis=dict(showgrid=True, gridcolor=GRID, tickmode="linear", dtick=1, title=dict(text="Moment (Red = Dominant Causal Fault Hotspot)", font=dict(color="#94a3b8")), tickfont=dict(color="#94a3b8"), range=[-1.1, num_moments - 0.1]),
        yaxis=dict(showgrid=False, showticklabels=False, range=[-0.8, max(0.8, n - 0.2)]),
        height=max(260, 85 * n + 95),
        margin=dict(l=40, r=20, t=50, b=45),
    )
    return fig

