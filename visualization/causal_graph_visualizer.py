"""Interactive NetworkX causal dependency graph visualization in Plotly."""

from __future__ import annotations

from typing import Dict, List, Tuple

import plotly.graph_objects as go

from intelligence.causal_graph import CausalDependencyGraph


DARK_BG = "#0b0f17"
SURFACE = "#111827"
TEXT = "#e5edf7"


def _layered_positions(graph: CausalDependencyGraph) -> Dict[str, Tuple[float, float]]:
    layers = {"circuit": 0.0, "noise": 1.3, "mechanism": 2.6, "outcome": 3.9}
    grouped: Dict[str, List[str]] = {"circuit": [], "noise": [], "mechanism": [], "outcome": []}
    for node, data in graph.graph.nodes(data=True):
        cat = data.get("category", "mechanism")
        grouped.setdefault(cat, []).append(node)

    pos: Dict[str, Tuple[float, float]] = {}
    for cat, nodes in grouped.items():
        x = layers.get(cat, 2.0)
        count = len(nodes)
        for idx, n in enumerate(nodes):
            y = (count - 1) / 2.0 - idx
            pos[n] = (x, y)
    return pos


def plot_causal_dag_plotly(
    graph: CausalDependencyGraph,
    selected_variable: str | None = None,
    title: str = "Causal Dependency Graph (Hypothesized vs Correlational vs Interventional)",
) -> go.Figure:
    pos = _layered_positions(graph)
    fig = go.Figure()

    status_styles = {
        "structural_hypothesized": ("#475569", "dot", 1.3, "Structural Hypothesis"),
        "correlational_observed": ("#f59e0b", "dash", 2.0, "Observational Correlation (Not Causal)"),
        "interventional_verified": ("#00d4ff", "solid", 3.0, "Controlled Intervention (do-calculus)"),
    }

    # Draw edges grouped by status for clean legend
    legend_added = set()
    for u, v, data in graph.graph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        status = data.get("edge_status", "structural_hypothesized")
        color, dash, width, label = status_styles.get(
            status, ("#475569", "dot", 1.3, "Structural")
        )
        show_leg = status not in legend_added
        legend_added.add(status)

        eff = data.get("estimated_effect")
        pval = data.get("p_value")
        corr = data.get("correlation_r")
        hover = f"{u} -> {v}<br>Status: {status}<br>{data.get('mechanism', '')}"
        if eff is not None:
            hover += f"<br>ATE={eff:+.4f} (p={pval:.4g})"
        elif corr is not None:
            hover += f"<br>Pearson r={corr:+.3f} (Correlation only)"

        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="text",
                hovertext=hover,
                name=label,
                legendgroup=status,
                showlegend=show_leg,
            )
        )

    cat_colors = {
        "circuit": "#3b82f6",
        "noise": "#a855f7",
        "mechanism": "#f59e0b",
        "outcome": "#10b981",
    }
    for cat, color in cat_colors.items():
        nodes = [n for n, d in graph.graph.nodes(data=True) if d.get("category") == cat]
        if not nodes:
            continue
        xs = [pos[n][0] for n in nodes]
        ys = [pos[n][1] for n in nodes]
        sizes = [26 if n == selected_variable else 18 for n in nodes]
        line_colors = ["#ffffff" if n == selected_variable else "#0b0f17" for n in nodes]

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                marker=dict(size=sizes, color=color, line=dict(color=line_colors, width=2)),
                text=[n.replace("_", " ") for n in nodes],
                textposition="top center",
                textfont=dict(color=TEXT, size=10),
                name=f"Node: {cat.title()}",
                hoverinfo="text",
                hovertext=[f"{n} ({cat})" for n in nodes],
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=15)),
        plot_bgcolor=DARK_BG,
        paper_bgcolor=SURFACE,
        font=dict(color=TEXT),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.4, 4.4]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=540,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(bgcolor="#182234", bordercolor="#24324a", borderwidth=1),
    )
    return fig
