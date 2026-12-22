"""Module 7 & 8: Experiment History & Research PDF Report Generator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import parse_qasm2_safe
from database.experiment_repository import ExperimentRepository
from reports.report_generator import ResearchReportGenerator


def render_history(repo: ExperimentRepository) -> None:
    st.markdown("## Experiment History & Reproducibility Archive")
    c1, c2, c3 = st.columns(3)
    all_exps = repo.list_experiments(limit=300)
    algs = ["ALL"] + sorted({e["algorithm"] for e in all_exps})
    noises = ["ALL"] + sorted({e["noise_type"] for e in all_exps})
    kinds = ["ALL"] + sorted({e["experiment_kind"] for e in all_exps})

    f_alg = c1.selectbox("Filter Algorithm", algs)
    f_noise = c2.selectbox("Filter Noise Model", noises)
    f_kind = c3.selectbox("Filter Experiment Kind", kinds)

    filtered = repo.list_experiments(algorithm=f_alg, noise_type=f_noise, experiment_kind=f_kind, limit=250)
    if not filtered:
        st.info("No matching experiments in database.")
        return

    df = pd.DataFrame(filtered)[
        [
            "experiment_id",
            "experiment_kind",
            "algorithm",
            "circuit_name",
            "noise_type",
            "noise_intensity",
            "tv_distance",
            "hellinger_distance",
            "success_probability_noisy",
            "failure_severity",
            "seed",
            "shots",
            "created_at",
        ]
    ]
    st.dataframe(df, use_container_width=True, hide_index=True)

    sel_id = st.selectbox("Select Experiment to Load into Active Session", [e["experiment_id"] for e in filtered])
    if st.button("Load Selected Experiment"):
        bundle = repo.get_experiment_bundle(sel_id)
        if bundle:
            exp = bundle["experiment"]
            st.session_state["active_experiment_id"] = sel_id
            st.session_state["active_spec"] = parse_qasm2_safe(exp["circuit_qasm"], name=exp["circuit_name"])
            st.session_state["active_noise"] = NoiseConfig(**{k: v for k, v in exp["noise_config"].items() if k in NoiseConfig.__dataclass_fields__})
            st.success(f"Loaded {sel_id} into active workspace.")


def render_reports(repo: ExperimentRepository) -> None:
    st.markdown("## Module 8: Research Report Generator (PDF)")
    st.caption("Generate publication-ready, reproducible PDF reports containing circuits, distributions, causal ATEs, repairs, and verification.")

    exps = repo.list_experiments(limit=150)
    if not exps:
        st.info("Run an experiment first in Overview or Quantum Laboratory to generate a PDF report.")
        return

    default_id = st.session_state.get("active_experiment_id", exps[0]["experiment_id"])
    exp_ids = [e["experiment_id"] for e in exps]
    idx = exp_ids.index(default_id) if default_id in exp_ids else 0
    chosen_id = st.selectbox("Select Experiment ID", exp_ids, index=idx)

    bundle = repo.get_experiment_bundle(chosen_id)
    if not bundle:
        st.error("Failed to retrieve experiment bundle.")
        return

    if st.button("Generate Reproducible PDF Report", type="primary"):
        gen = ResearchReportGenerator()
        with st.spinner("Rendering circuit diagrams, distribution plots, and building PDF..."):
            pdf_path = gen.generate_pdf(bundle)
        st.session_state["last_pdf_path"] = str(pdf_path)
        st.success(f"PDF generated: `{pdf_path}`")

    if "last_pdf_path" in st.session_state:
        from pathlib import Path
        p = Path(st.session_state["last_pdf_path"])
        if p.exists():
            with open(p, "rb") as fh:
                st.download_button(
                    label=f"Download {p.name}",
                    data=fh.read(),
                    file_name=p.name,
                    mime="application/pdf",
                )

    with st.expander("Preview Experiment Bundle Metadata"):
        st.json(
            {
                "experiment_id": bundle["experiment"]["experiment_id"],
                "interventions_count": len(bundle["interventions"]),
                "repairs_count": len(bundle["repairs"]),
                "agent_decisions_count": len(bundle["agent_decisions"]),
            }
        )
