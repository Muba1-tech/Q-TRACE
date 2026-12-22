"""Module 2: Noise Observatory — 6-channel noise sweep, comparison, and degradation heatmaps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from core.circuit_parser import build_example_circuit
from core.metrics import evaluate_distribution_metrics
from core.quantum_simulator import QuantumSimulator
from database.experiment_repository import ExperimentRepository
from visualization.noise_charts import (
    plot_distribution_comparison,
    plot_noise_heatmap,
    plot_noise_sensitivity_curves,
)


def render_noise_observatory(repo: ExperimentRepository) -> None:
    st.markdown("## Module 2: Noise Observatory")
    st.caption("Compare bit-flip, phase-flip, depolarizing, amplitude damping, phase damping, and measurement errors.")

    spec = st.session_state.get("active_spec") or build_example_circuit(
        SupportedAlgorithm.DEUTSCH_JOZSA, num_qubits=3
    )
    st.info(f"Active Circuit: **{spec.name}** ({len(spec.circuit.all_qubits())} qubits)")

    c1, c2, c3 = st.columns(3)
    channels = c1.multiselect(
        "Noise Channels to Sweep",
        [
            NoiseType.BIT_FLIP.value,
            NoiseType.PHASE_FLIP.value,
            NoiseType.DEPOLARIZING.value,
            NoiseType.AMPLITUDE_DAMPING.value,
            NoiseType.PHASE_DAMPING.value,
            NoiseType.MEASUREMENT.value,
        ],
        default=[
            NoiseType.BIT_FLIP.value,
            NoiseType.PHASE_FLIP.value,
            NoiseType.DEPOLARIZING.value,
            NoiseType.AMPLITUDE_DAMPING.value,
            NoiseType.MEASUREMENT.value,
        ],
    )
    max_strength = c2.slider("Max Noise Strength", 0.04, 0.30, 0.16, 0.02)
    shots = c3.number_input("Shots per Point", min_value=256, max_value=4096, value=1024, step=256)

    if st.button("Execute Noise Sensitivity Sweep", type="primary"):
        sim = QuantumSimulator()
        strengths = np.linspace(0.0, max_strength, 5)
        ideal = sim.run_ideal(spec.circuit, shots=int(shots), seed=42)
        rows = []
        progress = st.progress(0.0)
        total = max(1, len(channels) * len(strengths))
        step = 0
        for ch in channels:
            for s in strengths:
                ncfg = NoiseConfig.from_preset(NoiseType(ch), strength=float(s), measurement_prob=float(s) if ch == "measurement" else 0.0)
                noisy = sim.run_noisy(spec.circuit, ncfg, shots=int(shots), seed=42)
                m = evaluate_distribution_metrics(
                    ideal.counts, noisy.counts, spec.expected_outcomes or None, spec.get_success_predicate()
                )
                rows.append(
                    {
                        "noise_type": ch,
                        "strength": round(float(s), 4),
                        "tv_distance": m.tv_distance,
                        "hellinger_distance": m.hellinger_distance,
                        "classical_fidelity": m.classical_fidelity,
                        "success_probability": m.success_probability_noisy,
                    }
                )
                step += 1
                progress.progress(step / total)
        st.session_state["noise_sweep_df"] = pd.DataFrame(rows)

    if "noise_sweep_df" in st.session_state and not st.session_state["noise_sweep_df"].empty:
        df = st.session_state["noise_sweep_df"]
        col_a, col_b = st.columns(2)
        col_a.plotly_chart(plot_noise_sensitivity_curves(df), use_container_width=True)
        col_b.plotly_chart(plot_noise_heatmap(df, value_col="tv_distance"), use_container_width=True)
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Custom Composite Noise Inspector")
    with st.expander("Configure Multi-Channel Noise Profile"):
        nc1, nc2, nc3 = st.columns(3)
        bf = nc1.slider("Bit-Flip Prob", 0.0, 0.25, 0.02, 0.01)
        pf = nc1.slider("Phase-Flip Prob", 0.0, 0.25, 0.02, 0.01)
        dep1 = nc2.slider("1Q Depolarizing", 0.0, 0.25, 0.02, 0.01)
        dep2 = nc2.slider("2Q Depolarizing", 0.0, 0.35, 0.05, 0.01)
        ad = nc3.slider("Amplitude Damping", 0.0, 0.25, 0.02, 0.01)
        pd_g = nc3.slider("Phase Damping", 0.0, 0.25, 0.02, 0.01)
        ro = st.slider("Measurement Error Prob", 0.0, 0.25, 0.03, 0.01)
        if st.button("Simulate Custom Composite Noise"):
            sim = QuantumSimulator()
            cfg = NoiseConfig(
                noise_type=NoiseType.COMPOSITE,
                bit_flip_prob=bf,
                phase_flip_prob=pf,
                single_qubit_depolarizing=dep1,
                two_qubit_depolarizing=dep2,
                amplitude_damping_gamma=ad,
                phase_damping_gamma=pd_g,
                measurement_error_prob=ro,
            )
            st.session_state["active_noise"] = cfg
            ideal = sim.run_ideal(spec.circuit, shots=1024, seed=42)
            noisy = sim.run_noisy(spec.circuit, cfg, shots=1024, seed=42)
            st.plotly_chart(
                plot_distribution_comparison(ideal.probabilities, noisy.probabilities, title="Custom Composite Noise Impact"),
                use_container_width=True,
            )
