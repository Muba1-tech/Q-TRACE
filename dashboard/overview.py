"""Overview dashboard module."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from agents.orchestrator import QTraceOrchestrator
from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from config.settings import get_settings
from core.circuit_parser import build_example_circuit
from database.experiment_repository import ExperimentRepository


def render_overview(repo: ExperimentRepository) -> None:
    st.markdown("## Research Overview & Autonomous CCQRE Pipeline")
    st.caption(
        "Real-time telemetry from persisted SQLite experiments. All metrics originate from actual executed Cirq, PennyLane, and Mitiq runs."
    )

    summary = repo.get_dashboard_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Experiments", summary["total_experiments"])
    c2.metric("Circuits Tested", summary["circuits_tested"])
    c3.metric("Noise Models Tested", summary["noise_models_tested"])
    c4.metric("Failures Detected", summary["failures_detected"])

    c5, c6, c7, _ = st.columns(4)
    c5.metric("Candidate Repairs", summary["repairs_generated"])
    c6.metric("Verified Improvements", summary["improvements_verified"])
    c7.metric("Avg Simulation Time", f"{summary['avg_simulation_time_ms']:.1f} ms")

    st.divider()
    st.markdown("### Launch End-to-End 10-Agent CCQRE Pipeline")
    with st.form("quick_ccqre_form"):
        col1, col2, col3, col4 = st.columns(4)
        alg = col1.selectbox(
            "Algorithm",
            [
                SupportedAlgorithm.BELL_STATE.value,
                SupportedAlgorithm.GHZ_STATE.value,
                SupportedAlgorithm.TELEPORTATION.value,
                SupportedAlgorithm.DEUTSCH_JOZSA.value,
                SupportedAlgorithm.BERNSTEIN_VAZIRANI.value,
                SupportedAlgorithm.SUPERDENSE_CODING.value,
                SupportedAlgorithm.HALF_ADDER.value,
                SupportedAlgorithm.GROVER_SEARCH.value,
                SupportedAlgorithm.GROVER_SUDOKU.value,
                SupportedAlgorithm.QFT.value,
                SupportedAlgorithm.QEC_REPETITION.value,
                SupportedAlgorithm.QAOA_MAXCUT.value,
            ],
            index=0,
        )
        nq = col2.slider("Qubits (where scalable)", 2, 4, 3)
        ntype = col3.selectbox(
            "Noise Channel",
            [
                NoiseType.COMPOSITE.value,
                NoiseType.DEPOLARIZING.value,
                NoiseType.BIT_FLIP.value,
                NoiseType.PHASE_FLIP.value,
                NoiseType.AMPLITUDE_DAMPING.value,
                NoiseType.PHASE_DAMPING.value,
                NoiseType.MEASUREMENT.value,
            ],
            index=0,
        )
        strength = col4.slider("Noise Strength", 0.01, 0.25, 0.06, 0.01)

        c_left, c_mid, c_right = st.columns(3)
        redundant = c_left.checkbox("Inject Redundant Gates (demonstrate structural repair)", value=True)
        shots = c_mid.number_input("Shots", min_value=256, max_value=8192, value=1024, step=256)
        seed = c_right.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)
        submitted = st.form_submit_button("Execute Full 10-Agent Investigation", type="primary")

    if submitted:
        spec = build_example_circuit(alg, num_qubits=nq, redundant_pattern=redundant)
        ncfg = NoiseConfig.from_preset(NoiseType(ntype), strength=strength)
        prog_bar = st.progress(0.0, text="Initializing 10-agent CCQRE pipeline...")

        def _on_progress(step: int, total: int, label: str) -> None:
            prog_bar.progress(step / total, text=f"[{step}/{total}] Running {label}...")

        orch = QTraceOrchestrator(repository=repo)
        state = orch.run_full_pipeline(
            spec=spec,
            noise_config=ncfg,
            shots=int(shots),
            seed=int(seed),
            num_verification_seeds=3,
            persist=True,
            on_step_progress=_on_progress,
        )
        prog_bar.progress(1.0, text="10-agent CCQRE pipeline complete!")
        st.session_state["active_experiment_id"] = state.experiment_id
        st.session_state["active_spec"] = spec
        st.session_state["active_noise"] = ncfg
        st.session_state["last_pipeline_state"] = state
        st.success(
            f"Completed {state.experiment_id} | Severity={state.failure_metrics.failure_severity} | "
            f"Verdict={state.research_summary.get('final_verdict')}"
        )

    if "last_pipeline_state" in st.session_state:
        st.markdown("### Latest 10-Agent Decision Log")
        state = st.session_state["last_pipeline_state"]
        dec_df = pd.DataFrame([d.to_dict() for d in state.decisions])[
            ["step_order", "agent_name", "action", "decision_summary", "disagreement_flag"]
        ]
        st.dataframe(dec_df, use_container_width=True, hide_index=True)

        if st.button("Export PDF Research Report for This Run"):
            from reports.report_generator import ResearchReportGenerator
            bundle = repo.get_experiment_bundle(state.experiment_id)
            if bundle:
                pdf_p = ResearchReportGenerator().generate_pdf(bundle)
                with open(pdf_p, "rb") as fh:
                    st.download_button(
                        label=f"Download {pdf_p.name}",
                        data=fh.read(),
                        file_name=pdf_p.name,
                        mime="application/pdf",
                    )

    # Show benchmark showcase if benchmark results exist
    bench_csv = get_settings().benchmark_dir / "benchmark_summary.csv"
    bench_png = get_settings().benchmark_dir / "benchmark_comparison.png"
    if bench_csv.exists():
        with st.expander("Reproducible Multi-Algorithm Benchmark Suite Results", expanded=False):
            if bench_png.exists():
                st.image(str(bench_png), use_column_width=True)
            st.dataframe(pd.read_csv(bench_csv), use_container_width=True, hide_index=True)

    st.markdown("### Recent Persisted Experiments")
    recent = repo.list_experiments(limit=15)
    if recent:
        df = pd.DataFrame(recent)[
            [
                "experiment_id",
                "algorithm",
                "circuit_name",
                "noise_type",
                "noise_intensity",
                "tv_distance",
                "success_probability_noisy",
                "failure_severity",
                "created_at",
            ]
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No persisted experiments yet. Run the pipeline above or open Quantum Laboratory.")
