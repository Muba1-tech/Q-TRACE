"""Zero-Noise Extrapolation (ZNE) using Mitiq folding, custom global/local-2Q folding, and decay curve fits."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import cirq
import numpy as np
import plotly.graph_objects as go
from mitiq import zne

from config.experiment_config import NoiseConfig
from core.circuit_parser import CircuitSpec, get_measured_qubits, strip_measurements
from core.metrics import compute_success_probability, normalize_counts
from core.quantum_simulator import QuantumSimulator
from mitigation.measurement_mitigation import apply_measurement_mitigation


@dataclass
class ZNEResult:
    mitigated_probabilities: Dict[str, float]
    scale_factors: List[float]
    extrapolation_method: str
    scaled_distributions: Dict[float, Dict[str, float]]
    total_shots_used: int
    overhead_ms: float


def fold_global(circuit: cirq.Circuit, odd_scale: int) -> cirq.Circuit:
    """Global unitary folding U -> U (U^dag U)^k for odd integer scale_factor = 2k + 1."""
    if odd_scale <= 1:
        return circuit.copy()
    k = max(0, (int(odd_scale) - 1) // 2)
    body = strip_measurements(circuit)
    m_qubits = get_measured_qubits(circuit)
    inv_body = cirq.inverse(body)
    folded = body.copy()
    for _ in range(k):
        folded += inv_body + body
    folded.append(cirq.measure(*m_qubits, key="m"))
    return folded


def fold_local_2q(circuit: cirq.Circuit, odd_scale: int) -> cirq.Circuit:
    """Local two-qubit gate folding (replaces every 2Q gate G with G (G^dag G)^k)."""
    if odd_scale <= 1:
        return circuit.copy()
    repeats = max(1, int(odd_scale))
    body = strip_measurements(circuit)
    m_qubits = get_measured_qubits(circuit)
    has_3q = any(len(op.qubits) > 2 for op in body.all_operations())
    if has_3q:
        body = cirq.Circuit(
            cirq.decompose(body.all_operations(), keep=lambda op: len(op.qubits) <= 2)
        )

    ops: List[cirq.Operation] = []
    for op in body.all_operations():
        ops.append(op)
        if len(op.qubits) == 2:
            inv_op = cirq.inverse(op)
            for _ in range((repeats - 1) // 2):
                ops.append(inv_op)
                ops.append(op)
    out = cirq.Circuit(ops)
    out.append(cirq.measure(*m_qubits, key="m"))
    return out


def _fold_circuit_with_mitiq(circuit: cirq.Circuit, scale_factor: float, seed: int) -> cirq.Circuit:
    """Fold the unitary body of a Cirq circuit using Mitiq and reattach measurements."""
    if abs(scale_factor - 1.0) < 1e-9:
        return circuit.copy()

    unitary_body = strip_measurements(circuit)
    m_qubits = get_measured_qubits(circuit)
    has_3q = any(len(op.qubits) > 2 for op in unitary_body.all_operations())
    if has_3q:
        unitary_body = cirq.Circuit(
            cirq.decompose(unitary_body.all_operations(), keep=lambda op: len(op.qubits) <= 2)
        )

    folded = zne.scaling.fold_gates_at_random(
        unitary_body,
        scale_factor=float(scale_factor),
        seed=seed,
    )
    folded.append(cirq.measure(*m_qubits, key="m"))
    return folded


def apply_zero_noise_extrapolation(
    circuit: cirq.Circuit,
    noise_config: NoiseConfig,
    simulator: Optional[QuantumSimulator] = None,
    scale_factors: Sequence[float] = (1.0, 2.0, 3.0),
    extrapolation_method: str = "richardson",
    shots: int = 2048,
    seed: int = 42,
) -> ZNEResult:
    """Run Mitiq unitary gate-folding ZNE across computational-basis outcome probabilities."""
    sim = simulator or QuantumSimulator()
    t0 = time.perf_counter()
    scales = [float(s) for s in scale_factors]
    scaled_dists: Dict[float, Dict[str, float]] = {}
    all_keys: set[str] = set()

    for idx, sf in enumerate(scales):
        folded_qc = _fold_circuit_with_mitiq(circuit, scale_factor=sf, seed=seed + idx * 17)
        res = sim.run_noisy(folded_qc, noise_config=noise_config, shots=shots, seed=seed + idx)
        scaled_dists[sf] = res.probabilities
        all_keys.update(res.probabilities.keys())

    if extrapolation_method == "linear":
        factory = zne.inference.LinearFactory(scale_factors=scales)
    else:
        factory = zne.inference.RichardsonFactory(scale_factors=scales)

    mitigated_raw: Dict[str, float] = {}
    for key in sorted(all_keys):
        vals = [scaled_dists[sf].get(key, 0.0) for sf in scales]
        try:
            extrap_val = float(factory.extrapolate(scales, vals))
        except Exception:
            coeffs = np.polyfit(scales, vals, deg=1)
            extrap_val = float(coeffs[-1])
        mitigated_raw[key] = max(0.0, extrap_val)

    mitigated_probs = normalize_counts(mitigated_raw)
    if not mitigated_probs:
        mitigated_probs = scaled_dists[scales[0]]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ZNEResult(
        mitigated_probabilities=mitigated_probs,
        scale_factors=scales,
        extrapolation_method=extrapolation_method,
        scaled_distributions=scaled_dists,
        total_shots_used=shots * len(scales),
        overhead_ms=elapsed_ms,
    )


@dataclass
class ZNEDecayAnalysis:
    scale_factors: List[float]
    folding_mode: str
    ideal_success: float
    raw_success_by_scale: List[float]
    readout_cleaned_success_by_scale: List[float]
    std_err_by_scale: List[float]
    linear_estimate: float
    quadratic_estimate: float
    richardson_estimate: float
    linear_coeffs: List[float]
    quad_coeffs: List[float]


def run_zne_decay_analysis(
    spec: CircuitSpec,
    noise_config: NoiseConfig,
    scale_factors: Sequence[int] = (1, 3, 5),
    folding_mode: str = "local_2q",
    apply_readout_first: bool = True,
    shots: int = 1024,
    seed: int = 42,
    simulator: Optional[QuantumSimulator] = None,
) -> ZNEDecayAnalysis:
    """Evaluate readout-cleaned success probability E(lambda) across noise scales & fit zero-noise curves."""
    sim = simulator or QuantumSimulator()
    ideal_res = sim.run_ideal(spec.circuit, shots=shots, seed=seed)
    ideal_succ = compute_success_probability(
        ideal_res.probabilities, spec.expected_outcomes or None, spec.get_success_predicate(), ideal_res.probabilities
    )

    scales = [float(s) for s in scale_factors]
    raw_vals: List[float] = []
    clean_vals: List[float] = []
    se_vals: List[float] = []

    for idx, sf in enumerate(scales):
        if folding_mode == "global":
            folded = fold_global(spec.circuit, int(sf))
        elif folding_mode == "mitiq_random":
            folded = _fold_circuit_with_mitiq(spec.circuit, scale_factor=sf, seed=seed + idx * 13)
        else:
            folded = fold_local_2q(spec.circuit, int(sf))

        res = sim.run_noisy(folded, noise_config=noise_config, shots=shots, seed=seed + idx)
        p_raw = compute_success_probability(
            res.probabilities, spec.expected_outcomes or None, spec.get_success_predicate(), ideal_res.probabilities
        )
        raw_vals.append(p_raw)

        if apply_readout_first:
            rem = apply_measurement_mitigation(
                folded, res.counts, noise_config=noise_config, simulator=sim, calibration_shots=min(1024, shots), seed=seed + idx
            )
            p_clean = compute_success_probability(
                rem.mitigated_probabilities, spec.expected_outcomes or None, spec.get_success_predicate(), ideal_res.probabilities
            )
        else:
            p_clean = p_raw

        clean_vals.append(p_clean)
        se = float(np.sqrt(max(1e-9, p_clean * (1.0 - p_clean)) / shots))
        se_vals.append(se)

    lin_c = np.polyfit(scales[:2], clean_vals[:2], deg=1) if len(scales) >= 2 else np.array([0.0, clean_vals[0]])
    lin_est = float(np.clip(lin_c[-1], 0.0, 1.0))

    deg_q = min(2, len(scales) - 1)
    quad_c = np.polyfit(scales, clean_vals, deg=deg_q)
    quad_est = float(np.clip(quad_c[-1], 0.0, 1.0))

    try:
        rich_est = float(np.clip(zne.inference.RichardsonFactory.extrapolate(scales, clean_vals), 0.0, 1.0))
    except Exception:
        rich_est = quad_est

    return ZNEDecayAnalysis(
        scale_factors=scales,
        folding_mode=folding_mode,
        ideal_success=float(ideal_succ),
        raw_success_by_scale=raw_vals,
        readout_cleaned_success_by_scale=clean_vals,
        std_err_by_scale=se_vals,
        linear_estimate=lin_est,
        quadratic_estimate=quad_est,
        richardson_estimate=rich_est,
        linear_coeffs=[float(c) for c in lin_c],
        quad_coeffs=[float(c) for c in quad_c],
    )


def plot_zne_decay_curve_plotly(analysis: ZNEDecayAnalysis) -> go.Figure:
    """Plot measured E(lambda) +/- sigma against Linear and Quadratic/Richardson ZNE extrapolations."""
    x_grid = np.linspace(0.0, max(analysis.scale_factors), 60)
    y_lin = np.polyval(analysis.linear_coeffs, x_grid)
    y_quad = np.polyval(analysis.quad_coeffs, x_grid)

    fig = go.Figure()
    fig.add_hline(y=analysis.ideal_success, line_dash="dot", line_color="#10b981", annotation_text="Ideal Target")
    fig.add_trace(
        go.Scatter(
            x=x_grid, y=y_lin, mode="lines",
            name=f"Linear Fit (λ→0: {analysis.linear_estimate:.3f})",
            line=dict(color="#38bdf8", dash="dash", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_grid, y=y_quad, mode="lines",
            name=f"Quadratic/Richardson (λ→0: {analysis.richardson_estimate:.3f})",
            line=dict(color="#a855f7", width=2.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=analysis.scale_factors,
            y=analysis.readout_cleaned_success_by_scale,
            error_y=dict(type="data", array=analysis.std_err_by_scale, visible=True, color="#e5edf7"),
            mode="markers",
            marker=dict(size=10, color="#f59e0b"),
            name="Measured Readout-Cleaned E(λ)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0], y=[analysis.richardson_estimate],
            mode="markers",
            marker=dict(size=13, symbol="diamond", color="#10b981", line=dict(color="#ffffff", width=1.5)),
            name="Zero-Noise Intercept (λ=0)",
        )
    )

    fig.update_layout(
        title=dict(text=f"Zero-Noise Extrapolation Decay Curve ({analysis.folding_mode} folding)", font=dict(color="#e5edf7", size=15)),
        plot_bgcolor="#0b0f17",
        paper_bgcolor="#111827",
        font=dict(color="#e5edf7"),
        xaxis=dict(title="Noise Scale Factor λ (0 = Zero-Noise Limit)", gridcolor="#1e293b", range=[-0.2, max(analysis.scale_factors) + 0.3]),
        yaxis=dict(title="Algorithm Success Probability", gridcolor="#1e293b", range=[0.0, 1.08]),
        height=390,
        margin=dict(l=50, r=20, t=50, b=45),
    )
    return fig
