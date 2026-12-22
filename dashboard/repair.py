"""Module 5: Autonomous Circuit Repair, Dynamical Decoupling & Mitigation Comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.experiment_config import NoiseConfig, NoiseType, ObjectiveWeights, SupportedAlgorithm
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import build_example_circuit, circuit_to_qasm2
from database.experiment_repository import ExperimentRepository
from intelligence.optimization_engine import (
    OptimizationEngine,
    assess_mitigation_recoverability,
)
from mitigation.mitigation_manager import MitigationManager
from mitigation.zero_noise_extrapolation import (
    plot_zne_decay_curve_plotly,
    run_zne_decay_analysis,
)
from visualization.performance_charts import plot_repair_candidates_plotly


def render_repair(repo: ExperimentRepository) -> None:
    st.markdown("## Module 5: Autonomous Circuit Repair & Error Suppression")
    st.caption(
        "Generates equivalence-screened structural passes, Dynamical Decoupling (CPMG), and mitigation hybrids ranked by J(C)."
    )

    spec = st.session_state.get("active_spec") or build_example_circuit(
        SupportedAlgorithm.BELL_STATE, redundant_pattern=True
    )
    ncfg = st.session_state.get("active_noise") or NoiseConfig.from_preset(
        NoiseType.DEPOLARIZING, strength=0.05, measurement_prob=0.04
    )

    # Decoherence cliff / recoverability advisory
    adv = assess_mitigation_recoverability(analyze_circuit(spec.circuit), ncfg)
    if adv["regime"] == "DECOHERENCE_CLIFF_RISK":
        st.error(
            f"Decoherence Cliff Advisory ({adv['regime']}, est. circuit survival={adv['estimated_circuit_survival_prob']:.2%}): {adv['advisory']}"
        )
    elif adv["regime"] == "BORDERLINE":
        st.warning(
            f"Recoverability Advisory ({adv['regime']}, est. survival={adv['estimated_circuit_survival_prob']:.2%}): {adv['advisory']}"
        )
    else:
        st.info(
            f"Recoverability Advisory ({adv['regime']}, est. survival={adv['estimated_circuit_survival_prob']:.2%}): {adv['advisory']}"
        )

    st.markdown("### Multi-Objective Weight Configuration")
    w1, w2, w3, w4, w5 = st.columns(5)
    alpha = w1.slider("alpha (TV Loss)", 0.0, 1.0, 0.45, 0.05)
    beta = w2.slider("beta (Depth)", 0.0, 1.0, 0.20, 0.05)
    gamma = w3.slider("gamma (Gate Count)", 0.0, 1.0, 0.15, 0.05)
    delta = w4.slider("delta (Sensitivity)", 0.0, 1.0, 0.15, 0.05)
    eps = w5.slider("eps (Exec Cost)", 0.0, 1.0, 0.05, 0.05)
    include_mit = st.checkbox("Include Mitigation Hybrid Candidates (Readout + Mitiq ZNE)", value=True)

    c_opt, c_mit = st.columns(2)
    if c_opt.button("Generate & Rank Repair Candidates", type="primary"):
        weights = ObjectiveWeights(
            alpha_fidelity_loss=alpha,
            beta_depth=beta,
            gamma_gate_count=gamma,
            delta_noise_sensitivity=delta,
            epsilon_execution_cost=eps,
        )
        engine = OptimizationEngine()
        with st.spinner("Generating structural, Dynamical Decoupling & hybrid candidates + checking equivalence..."):
            cands = engine.generate_and_rank_candidates(
                spec, ncfg, weights=weights, shots=1024, seed=42, include_mitigation=include_mit
            )
        st.session_state["repair_candidates"] = cands

    if c_mit.button("Benchmark All 5 Error Mitigation Protocols"):
        with st.spinner("Running Readout Inversion, Sparse M3-style, Mitiq ZNE, Combined, and Pauli Twirling..."):
            mit_evals = MitigationManager().evaluate_all_methods(spec, ncfg, shots=1024, seed=42)
        st.session_state["mitigation_bench"] = [e.to_dict() for e in mit_evals]

    if "repair_candidates" in st.session_state and st.session_state["repair_candidates"]:
        cands = st.session_state["repair_candidates"]
        rows = [c.to_dict() for c in cands]
        st.plotly_chart(plot_repair_candidates_plotly(rows), use_container_width=True)

        df = pd.DataFrame(rows)[
            [
                "candidate_name",
                "strategy",
                "circuit_depth",
                "gate_count",
                "tv_distance",
                "success_probability_noisy",
                "execution_cost_ratio",
                "objective_score",
                "equivalence_passed",
                "process_fidelity",
            ]
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)

        sel_name = st.selectbox("Inspect Repaired OpenQASM 2.0", [c.candidate_name for c in cands])
        chosen = next(c for c in cands if c.candidate_name == sel_name)
        st.code(circuit_to_qasm2(chosen.spec.circuit), language="text")

    if "mitigation_bench" in st.session_state:
        st.markdown("### Error Mitigation Protocol Benchmark (Including Computational Overhead)")
        st.dataframe(pd.DataFrame(st.session_state["mitigation_bench"]), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Zero-Noise Extrapolation (ZNE) Decay Curve & Folding Analyzer")
    st.caption(
        "Evaluates Readout-Cleaned E(λ) across noise scales λ = {1, 3, 5} and compares Linear, Quadratic, and Richardson λ → 0 extrapolators."
    )
    z1, z2, z3 = st.columns(3)
    fold_mode = z1.selectbox("Unitary Folding Strategy", ["local_2q", "global", "mitiq_random"])
    ro_first = z2.checkbox("Apply Readout Matrix Inversion Before ZNE", value=True)
    zne_shots = z3.number_input("Shots per λ Scale", 256, 4096, 1024, 256, key="zne_decay_shots")
    if st.button("Run ZNE Decay Curve Analysis (λ = 1, 3, 5)"):
        with st.spinner("Running folded circuits across λ = [1, 3, 5]..."):
            za = run_zne_decay_analysis(
                spec,
                ncfg,
                scale_factors=(1, 3, 5),
                folding_mode=fold_mode,
                apply_readout_first=ro_first,
                shots=int(zne_shots),
                seed=42,
            )
        st.session_state["zne_decay"] = za

    if "zne_decay" in st.session_state:
        za = st.session_state["zne_decay"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ideal Success", f"{za.ideal_success:.4f}")
        m2.metric("Noisy λ=1 (Cleaned)", f"{za.readout_cleaned_success_by_scale[0]:.4f}")
        m3.metric("Linear ZNE (λ→0)", f"{za.linear_estimate:.4f}")
        m4.metric("Richardson ZNE (λ→0)", f"{za.richardson_estimate:.4f}")
        st.plotly_chart(plot_zne_decay_curve_plotly(za), use_container_width=True)
