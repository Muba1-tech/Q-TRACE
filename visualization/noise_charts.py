"""Probability distribution, noise sensitivity curve, and error heatmap visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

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
BLUE = "#3b82f6"
GREEN = "#10b981"
RED = "#ef4444"
AMBER = "#f59e0b"


def plot_distribution_comparison(
    ideal_probs: Dict[str, float],
    noisy_probs: Dict[str, float],
    mitigated_probs: Optional[Dict[str, float]] = None,
    title: str = "Measurement Probability Distribution: Ideal vs Noisy",
    mitigated_label: str = "Repaired / Mitigated",
) -> go.Figure:
    keys = sorted(set(ideal_probs.keys()) | set(noisy_probs.keys()) | (set(mitigated_probs.keys()) if mitigated_probs else set()))
    # Limit display to top 24 bitstrings by max mass if huge state space
    if len(keys) > 24:
        keys.sort(
            key=lambda k: max(
                ideal_probs.get(k, 0.0),
                noisy_probs.get(k, 0.0),
                mitigated_probs.get(k, 0.0) if mitigated_probs else 0.0,
            ),
            reverse=True,
        )
        keys = sorted(keys[:24])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Ideal",
            x=keys,
            y=[ideal_probs.get(k, 0.0) for k in keys],
            marker_color=CYAN,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Noisy Baseline",
            x=keys,
            y=[noisy_probs.get(k, 0.0) for k in keys],
            marker_color=RED,
        )
    )
    if mitigated_probs is not None:
        fig.add_trace(
            go.Bar(
                name=mitigated_label,
                x=keys,
                y=[mitigated_probs.get(k, 0.0) for k in keys],
                marker_color=GREEN,
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=15)),
        barmode="group",
        plot_bgcolor=DARK_BG,
        paper_bgcolor=SURFACE,
        font=dict(color=TEXT),
        xaxis=dict(title="Basis State", gridcolor="#1e293b", tickfont=dict(family="monospace")),
        yaxis=dict(title="Probability", gridcolor="#1e293b", range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=370,
        margin=dict(l=45, r=20, t=55, b=45),
    )
    return fig


def plot_noise_sensitivity_curves(df: pd.DataFrame, title: str = "Noise Sensitivity Sweep") -> go.Figure:
    """Plot TV Distance and Success Probability across varying noise strength & channel types."""
    fig = go.Figure()
    palette = [CYAN, BLUE, AMBER, GREEN, RED, "#a855f7", "#ec4899"]
    for idx, ntype in enumerate(sorted(df["noise_type"].unique())):
        sub = df[df["noise_type"] == ntype].sort_values("strength")
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=sub["strength"],
                y=sub["tv_distance"],
                mode="lines+markers",
                name=f"{ntype} (TV)",
                line=dict(color=color, width=2.4),
                marker=dict(size=7),
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=15)),
        plot_bgcolor=DARK_BG,
        paper_bgcolor=SURFACE,
        font=dict(color=TEXT),
        xaxis=dict(title="Noise Strength Parameter", gridcolor="#1e293b"),
        yaxis=dict(title="Total Variation Distance (TV)", gridcolor="#1e293b", range=[0, 1.0]),
        height=380,
        margin=dict(l=50, r=20, t=50, b=45),
    )
    return fig


def plot_noise_heatmap(df: pd.DataFrame, value_col: str = "tv_distance", title: str = "Noise Degradation Heatmap") -> go.Figure:
    pivot = df.pivot_table(index="noise_type", columns="strength", values=value_col, aggfunc="mean")
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[f"{c:.3f}" for c in pivot.columns],
            y=list(pivot.index),
            colorscale="Cividis",
            colorbar=dict(title=value_col),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=15)),
        plot_bgcolor=DARK_BG,
        paper_bgcolor=SURFACE,
        font=dict(color=TEXT),
        xaxis=dict(title="Noise Strength"),
        yaxis=dict(title="Noise Channel"),
        height=350,
        margin=dict(l=90, r=20, t=50, b=45),
    )
    return fig


def save_distribution_matplotlib(
    ideal_probs: Dict[str, float],
    noisy_probs: Dict[str, float],
    out_path: Path,
    repaired_probs: Optional[Dict[str, float]] = None,
    title: str = "Ideal vs Noisy Distribution",
) -> Path:
    keys = sorted(set(ideal_probs.keys()) | set(noisy_probs.keys()) | (set(repaired_probs.keys()) if repaired_probs else set()))
    if len(keys) > 16:
        keys.sort(key=lambda k: max(ideal_probs.get(k, 0), noisy_probs.get(k, 0)), reverse=True)
        keys = sorted(keys[:16])

    x = np.arange(len(keys))
    width = 0.27 if repaired_probs is not None else 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    ax.bar(x - width, [ideal_probs.get(k, 0.0) for k in keys], width, label="Ideal", color=CYAN)
    ax.bar(x if repaired_probs else x + width / 2, [noisy_probs.get(k, 0.0) for k in keys], width, label="Noisy", color=RED)
    if repaired_probs is not None:
        ax.bar(x + width, [repaired_probs.get(k, 0.0) for k in keys], width, label="Repaired/Mitigated", color=GREEN)

    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=30, ha="right", color=TEXT, fontsize=8)
    ax.tick_params(axis="y", colors=TEXT)
    ax.set_ylabel("Probability", color=TEXT)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, color=TEXT, fontsize=11)
    ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.6)
    ax.legend(facecolor=SURFACE, edgecolor="#334155", labelcolor=TEXT, fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    return out_path
