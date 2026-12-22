"""Intervention forest plots, optimization ranking charts, and benchmark comparison figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go


DARK_BG = "#0b0f17"
SURFACE = "#111827"
TEXT = "#e5edf7"
CYAN = "#00d4ff"
GREEN = "#10b981"
RED = "#ef4444"
AMBER = "#f59e0b"


def plot_intervention_effects_plotly(interventions: List[Dict[str, Any]]) -> go.Figure:
    """Forest plot of Average Treatment Effects (ATE) on TV distance with 95% confidence intervals."""
    if not interventions:
        return go.Figure()

    factors = [iv["factor_name"] for iv in interventions]
    effects = [float(iv["estimated_effect"]) for iv in interventions]
    err_plus = [float(iv["ci_high"]) - float(iv["estimated_effect"]) for iv in interventions]
    err_minus = [float(iv["estimated_effect"]) - float(iv["ci_low"]) for iv in interventions]
    colors = [GREEN if e < 0 else RED for e in effects]

    fig = go.Figure()
    fig.add_vline(x=0.0, line_dash="dash", line_color="#64748b")
    fig.add_trace(
        go.Scatter(
            x=effects,
            y=factors,
            mode="markers",
            marker=dict(size=12, color=colors),
            error_x=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color=TEXT,
                thickness=1.8,
            ),
            hovertext=[
                f"{iv['factor_name']}: ATE={iv['estimated_effect']:+.4f}, "
                f"95% CI [{iv['ci_low']:+.4f}, {iv['ci_high']:+.4f}], p={iv['p_value']:.4g}"
                for iv in interventions
            ],
            hoverinfo="text",
            name="ATE on TV Distance",
        )
    )
    fig.update_layout(
        title=dict(
            text="Controlled Intervention Effects (ATE on TV Distance, 95% CI)",
            font=dict(color=TEXT, size=15),
        ),
        plot_bgcolor=DARK_BG,
        paper_bgcolor=SURFACE,
        font=dict(color=TEXT),
        xaxis=dict(title="Change in TV Distance (Negative = Noise/Error Reduction Improves Output)", gridcolor="#1e293b"),
        yaxis=dict(title="Intervened Factor", gridcolor="#1e293b", autorange="reversed"),
        height=max(260, 55 * len(factors) + 120),
        margin=dict(l=140, r=25, t=55, b=45),
    )
    return fig


def plot_repair_candidates_plotly(repairs: List[Dict[str, Any]]) -> go.Figure:
    """Compare multi-objective cost J(C) and TV distance across repair candidates."""
    if not repairs:
        return go.Figure()

    names = [r["candidate_name"] for r in repairs]
    scores = [float(r["objective_score"]) for r in repairs]
    tvs = [float(r.get("tv_after", r.get("tv_distance", 0.0))) for r in repairs]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Objective J(C) (Lower = Better)", x=names, y=scores, marker_color=CYAN))
    fig.add_trace(go.Bar(name="Post-Repair TV Distance", x=names, y=tvs, marker_color=GREEN))
    fig.update_layout(
        title=dict(text="Candidate Circuit Repairs: Objective J(C) & TV Distance", font=dict(color=TEXT, size=15)),
        barmode="group",
        plot_bgcolor=DARK_BG,
        paper_bgcolor=SURFACE,
        font=dict(color=TEXT),
        xaxis=dict(tickangle=-18, gridcolor="#1e293b"),
        yaxis=dict(title="Score / Distance", gridcolor="#1e293b"),
        height=370,
        margin=dict(l=50, r=20, t=50, b=95),
    )
    return fig


def save_intervention_matplotlib(interventions: List[Dict[str, Any]], out_path: Path) -> Path:
    factors = [iv["factor_name"] for iv in interventions]
    effects = [float(iv["estimated_effect"]) for iv in interventions]
    lows = [max(0.0, float(iv["estimated_effect"]) - float(iv["ci_low"])) for iv in interventions]
    highs = [max(0.0, float(iv["ci_high"]) - float(iv["estimated_effect"])) for iv in interventions]

    fig, ax = plt.subplots(figsize=(7.0, max(2.4, 0.5 * len(factors) + 1.0)))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    y = np.arange(len(factors))
    ax.axvline(0.0, color="#64748b", linestyle="--", lw=1.2)
    ax.errorbar(
        effects, y, xerr=[lows, highs], fmt="o", color=CYAN, ecolor=TEXT, capsize=4, markersize=7
    )
    ax.set_yticks(y)
    ax.set_yticklabels(factors, color=TEXT, fontsize=9)
    ax.invert_yaxis()
    ax.tick_params(axis="x", colors=TEXT)
    ax.set_xlabel("Estimated Causal Effect (ATE on TV Distance)", color=TEXT)
    ax.set_title("Controlled Intervention Effects (95% CI)", color=TEXT, fontsize=11)
    ax.grid(axis="x", color="#1e293b", linestyle="--", alpha=0.6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    return out_path
