"""Module 3: Causal Intelligence Center — Macro DAG + Micro-CCQRE Gate-Level Fault Heatmap."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import build_example_circuit
from core.metrics import evaluate_distribution_metrics
from core.quantum_simulator import QuantumSimulator
from database.experiment_repository import ExperimentRepository
from intelligence.causal_graph import CausalDependencyGraph
from intelligence.hypothesis_manager import HypothesisManager
from intelligence.intervention_engine import InterventionEngine
from intelligence.micro_causal import localize_gate_faults, localize_moment_faults
from visualization.causal_graph_visualizer import plot_causal_dag_plotly
from visualization.circuit_visualizer import plot_causal_circuit_heatmap_plotly
from visualization.performance_charts import plot_intervention_effects_plotly


def render_causal_center(repo: ExperimentRepository) -> None:
    st.markdown("## Module 3: Causal Intelligence Center")
    st.caption(
        "Distinguishes observational correlation (non-causal) from controlled do(X = x') interventions at both channel and individual-gate levels."
    )

    spec = st.session_state.get("active_spec") or build_example_circuit(
        SupportedAlgorithm.GHZ_STATE, num_qubits=3
    )
    ncfg = st.session_state.get("active_noise") or NoiseConfig.from_preset(
        NoiseType.COMPOSITE, strength=0.05
    )

    tab_macro, tab_micro = st.tabs(["Macro Causal DAG & Channel Interventions", "Micro-CCQRE Gate Fault Heatmap"])

    with tab_macro:
        c1, c2, c3 = st.columns(3)
        shots = c1.number_input("Intervention Shots", 256, 4096, 1024, 256)
        n_seeds = c2.slider("Paired Seeds (K)", 3, 8, 4)
        selected_var = c3.selectbox(
            "Inspect Causal Graph Variable",
            list(CausalDependencyGraph.NODE_CATEGORIES.keys()),
            index=list(CausalDependencyGraph.NODE_CATEGORIES.keys()).index("tv_distance"),
        )

        if st.button("Run Controlled Causal Intervention Suite", type="primary"):
            with st.spinner("Executing paired do(...) ablation interventions..."):
                sim = QuantumSimulator()
                ideal = sim.run_ideal(spec.circuit, shots=int(shots), seed=42)
                noisy = sim.run_noisy(spec.circuit, ncfg, shots=int(shots), seed=42)
                metrics = evaluate_distribution_metrics(
                    ideal.counts, noisy.counts, spec.expected_outcomes or None, spec.get_success_predicate()
                )

                iv_engine = InterventionEngine(simulator=sim)
                ivs = iv_engine.run_factor_ablation_suite(
                    spec, ncfg, shots=int(shots), base_seed=100, num_seeds=int(n_seeds)
                )
                dag = CausalDependencyGraph()
                history = repo.list_experiments(limit=100)
                corr_summary = dag.update_from_observational_history(history)
                part_corr = dag.compute_partial_correlations(history)
                exp_id = st.session_state.get("active_experiment_id", "LIVE-CAUSAL")
                dag.update_from_interventions([i.to_dict() for i in ivs], experiment_id=exp_id)

                hyps = HypothesisManager().evaluate_hypotheses(
                    analyze_circuit(spec.circuit), ncfg, metrics, ivs
                )
                st.session_state["causal_dag"] = dag
                st.session_state["causal_ivs"] = ivs
                st.session_state["causal_hyps"] = hyps
                st.session_state["causal_corr"] = corr_summary
                st.session_state["causal_part_corr"] = part_corr

        dag = st.session_state.get("causal_dag") or CausalDependencyGraph()
        st.plotly_chart(plot_causal_dag_plotly(dag, selected_variable=selected_var), use_container_width=True)

        info = dag.inspect_variable(selected_var)
        col_u, col_d = st.columns(2)
        col_u.markdown(f"**Upstream Contributors to `{selected_var}`**")
        col_u.write(info["upstream_contributors"] or ["None (root variable)"])
        col_d.markdown(f"**Downstream Impacts from `{selected_var}`**")
        col_d.write(info["downstream_impacts"] or ["None (terminal outcome)"])

        if "causal_ivs" in st.session_state and st.session_state["causal_ivs"]:
            ivs = st.session_state["causal_ivs"]
            iv_dicts = [i.to_dict() for i in ivs]
            st.plotly_chart(plot_intervention_effects_plotly(iv_dicts), use_container_width=True)

            st.markdown("### Controlled Intervention Evidence (Experimental Causation)")
            st.dataframe(
                pd.DataFrame(iv_dicts)[
                    [
                        "factor_name",
                        "baseline_value",
                        "intervened_value",
                        "estimated_effect",
                        "ci_low",
                        "ci_high",
                        "p_value",
                        "attribution_fraction",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        if "causal_hyps" in st.session_state:
            st.markdown("### Causal Hypothesis Adjudication")
            st.dataframe(
                pd.DataFrame([h.to_dict() for h in st.session_state["causal_hyps"]]),
                use_container_width=True,
                hide_index=True,
            )

        if st.session_state.get("causal_corr"):
            st.markdown("### Observational Correlation & Partial Correlation (Non-Causal Reference Only)")
            st.warning("Correlation across heterogeneous past experiments is confounded by depth, algorithm, and gate count.")
            st.json({
                "bivariate_pearson": st.session_state["causal_corr"],
                "partial_correlation_adjusted": st.session_state.get("causal_part_corr", {}),
            })

    with tab_micro:
        st.caption(
            "Micro-CCQRE runs per-gate or per-moment do(noise = 0) ablations to identify exact gate and layer fault hotspots."
        )
        mc1, mc2 = st.columns(2)
        if mc1.button("Localize Gate-Level Causal Faults", type="primary"):
            with st.spinner("Ablating individual gate noise instances across paired seeds..."):
                attrs, q_scores = localize_gate_faults(spec, ncfg, shots=1024, base_seed=77, num_seeds=3)
            st.session_state["micro_attrs"] = [a.to_dict() for a in attrs]
            st.session_state["micro_q_scores"] = q_scores

        if mc2.button("Fast Layer/Moment Fault Localization"):
            with st.spinner("Ablating circuit execution moments..."):
                layers = localize_moment_faults(spec, ncfg, shots=512, base_seed=77, num_seeds=3)
            st.session_state["micro_layers"] = layers

        if "micro_attrs" in st.session_state:
            attrs = st.session_state["micro_attrs"]
            st.plotly_chart(
                plot_causal_circuit_heatmap_plotly(spec.circuit, attrs),
                use_container_width=True,
            )
            col_t, col_q = st.columns([2, 1])
            col_t.markdown("#### Ranked Gate Causal Attributions")
            col_t.dataframe(pd.DataFrame(attrs), use_container_width=True, hide_index=True)
            col_q.markdown("#### Qubit Fault Vulnerability")
            q_df = pd.DataFrame(
                [{"qubit": f"q{k}", "cumulative_tv_harm": round(v, 4)} for k, v in st.session_state["micro_q_scores"].items()]
            )
            col_q.dataframe(q_df, use_container_width=True, hide_index=True)

        if "micro_layers" in st.session_state:
            st.markdown("#### Moment / Layer Causal Fault Ranking")
            st.dataframe(pd.DataFrame(st.session_state["micro_layers"]), use_container_width=True, hide_index=True)
