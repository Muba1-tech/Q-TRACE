"""Module 4: Counterfactual Explorer — interactive 'What-if?' quantum experiments."""

from __future__ import annotations

import streamlit as st

from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from core.circuit_parser import build_example_circuit, strip_measurements
from core.metrics import normalize_counts
from database.experiment_repository import ExperimentRepository
from intelligence.counterfactual_engine import CounterfactualEngine
from intelligence.optimization_engine import _noise_aware_compile, _reattach_measurements
from mitigation.measurement_mitigation import apply_measurement_mitigation
from visualization.noise_charts import plot_distribution_comparison


def render_counterfactual(repo: ExperimentRepository) -> None:
    st.markdown("## Module 4: Counterfactual Explorer")
    st.caption("Ask counterfactual questions, run controlled alternative worlds, and compare predictions vs measured outcomes.")

    spec = st.session_state.get("active_spec") or build_example_circuit(
        SupportedAlgorithm.BELL_STATE, redundant_pattern=True
    )
    ncfg = st.session_state.get("active_noise") or NoiseConfig.from_preset(
        NoiseType.COMPOSITE, strength=0.06
    )

    q_type = st.selectbox(
        "Counterfactual Question",
        [
            "What if a selected noise parameter were reduced?",
            "What if the noise channel model changed?",
            "What if circuit depth / redundant gates were reduced?",
            "What if measurement error mitigation were applied?",
        ],
    )

    c1, c2, c3 = st.columns(3)
    shots = c1.number_input("Shots", 256, 4096, 1024, 256, key="cf_shots")
    seed = c2.number_input("Seed", 0, 99999, 42, key="cf_seed")
    n_seeds = c3.slider("Paired Seeds", 2, 6, 4, key="cf_nseeds")

    target_param = "all_noise"
    reduction_pct = 50
    new_noise_type = NoiseType.AMPLITUDE_DAMPING.value
    if q_type == "What if a selected noise parameter were reduced?":
        p1, p2 = st.columns(2)
        target_param = p1.selectbox(
            "Target Noise Parameter",
            [
                "all_noise",
                "two_qubit_depolarizing",
                "single_qubit_depolarizing",
                "measurement_error_prob",
                "bit_flip_prob",
                "phase_flip_prob",
                "amplitude_damping_gamma",
                "phase_damping_gamma",
            ],
        )
        reduction_pct = p2.slider("Reduction (%)", 10, 100, 50, 10)
    elif q_type == "What if the noise channel model changed?":
        new_noise_type = st.selectbox(
            "Alternative Noise Channel",
            [n.value for n in NoiseType if n != NoiseType.NONE],
        )

    if st.button("Execute Counterfactual Experiment", type="primary"):
        engine = CounterfactualEngine()
        with st.spinner("Running baseline vs counterfactual world across paired random seeds..."):
            if q_type == "What if a selected noise parameter were reduced?":
                out = engine.run_noise_reduction_counterfactual(
                    spec, ncfg, target_parameter=target_param,
                    reduction_fraction=reduction_pct / 100.0,
                    shots=int(shots), seed=int(seed), num_seeds=int(n_seeds),
                )
            elif q_type == "What if the noise channel model changed?":
                out = engine.run_noise_model_swap_counterfactual(
                    spec, ncfg, new_noise_type=NoiseType(new_noise_type),
                    shots=int(shots), seed=int(seed), num_seeds=int(n_seeds),
                )
            elif q_type == "What if circuit depth / redundant gates were reduced?":
                from core.circuit_parser import CircuitSpec
                compiled = _reattach_measurements(_noise_aware_compile(strip_measurements(spec.circuit)), spec.circuit)
                cf_spec = CircuitSpec(
                    circuit=compiled,
                    algorithm=spec.algorithm,
                    name=f"{spec.name} [Simplified]",
                    description="Noise-aware simplified counterfactual circuit.",
                    expected_outcomes=spec.expected_outcomes,
                    success_predicate_name=spec.success_predicate_name,
                )
                out = engine.run_circuit_transformation_counterfactual(
                    spec, cf_spec, ncfg, shots=int(shots), seed=int(seed), num_seeds=int(n_seeds)
                )
            else:
                def _mit(counts, s):
                    return apply_measurement_mitigation(
                        spec.circuit, counts, ncfg, simulator=engine.simulator, calibration_shots=min(512, int(shots)), seed=s
                    ).mitigated_probabilities

                out = engine.run_mitigation_counterfactual(
                    spec, ncfg, mitigate_fn=_mit, shots=int(shots), seed=int(seed), num_seeds=int(n_seeds)
                )

            st.session_state["last_cf_outcome"] = out
            # Save counterfactual run to repository
            from core.experiment_manager import ExperimentManager
            from core.circuit_analyzer import analyze_circuit
            from core.circuit_parser import circuit_to_qasm2
            an = analyze_circuit(spec.circuit)
            repo.save_experiment(
                {
                    "experiment_id": ExperimentManager.new_experiment_id("CF"),
                    "parent_experiment_id": st.session_state.get("active_experiment_id"),
                    "experiment_kind": "counterfactual",
                    "algorithm": spec.algorithm,
                    "circuit_name": spec.name,
                    "num_qubits": an.num_qubits,
                    "circuit_depth": an.circuit_depth,
                    "gate_count": an.gate_count,
                    "two_qubit_gate_count": an.two_qubit_gate_count,
                    "shots": int(shots),
                    "seed": int(seed),
                    "noise_type": ncfg.noise_type.value,
                    "noise_intensity": ncfg.effective_intensity(),
                    "noise_config": ncfg.to_dict(),
                    "circuit_qasm": circuit_to_qasm2(spec.circuit),
                    "ideal_counts": out.ideal_counts,
                    "noisy_counts": out.counterfactual_counts,
                    "metrics": out.counterfactual_metrics.to_dict(),
                    "tv_distance": out.counterfactual_metrics.tv_distance,
                    "hellinger_distance": out.counterfactual_metrics.hellinger_distance,
                    "classical_fidelity": out.counterfactual_metrics.classical_fidelity,
                    "success_probability_ideal": out.counterfactual_metrics.success_probability_ideal,
                    "success_probability_noisy": out.counterfactual_metrics.success_probability_noisy,
                    "failure_severity": out.counterfactual_metrics.failure_severity,
                    "simulation_time_ms": 0.0,
                    "notes": out.question,
                }
            )

    if "last_cf_outcome" in st.session_state:
        out = st.session_state["last_cf_outcome"]
        st.markdown(f"#### {out.question}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Predicted TV Change", f"{out.predicted_tv_change:+.4f}")
        k2.metric("Measured TV Change", f"{out.measured_tv_change:+.4f}")
        k3.metric("Success Gain", f"{out.measured_success_change:+.4f}")
        k4.metric("p-value (95% CI)", f"{out.p_value:.4g}", delta=f"[{out.ci_low:+.3f}, {out.ci_high:+.3f}]")

        st.plotly_chart(
            plot_distribution_comparison(
                normalize_counts(out.ideal_counts),
                normalize_counts(out.baseline_counts),
                mitigated_probs=normalize_counts(out.counterfactual_counts),
                mitigated_label="Counterfactual World",
                title="Side-by-Side Distribution: Baseline vs Counterfactual World",
            ),
            use_container_width=True,
        )
        with st.expander("Experimental Conditions & Uncertainty Details"):
            st.json(out.to_dict())
