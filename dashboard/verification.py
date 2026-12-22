"""Module 6: Independent Scientific Verification."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from core.circuit_parser import build_example_circuit
from database.experiment_repository import ExperimentRepository
from intelligence.optimization_engine import OptimizationEngine
from verification.verification_engine import VerificationEngine


def render_verification(repo: ExperimentRepository) -> None:
    st.markdown("## Module 6: Independent Scientific Verification")
    st.caption(
        "Audits repair candidates via exact unitary equivalence, multi-seed statistical tests, and unseen held-out noise models."
    )

    spec = st.session_state.get("active_spec") or build_example_circuit(
        SupportedAlgorithm.BELL_STATE, redundant_pattern=True
    )
    ncfg = st.session_state.get("active_noise") or NoiseConfig.from_preset(
        NoiseType.DEPOLARIZING, strength=0.05, measurement_prob=0.04
    )

    cands = st.session_state.get("repair_candidates")
    n_seeds = st.slider("Independent Replication Seeds", 3, 8, 4)

    if st.button("Run Independent Verification Audit", type="primary"):
        if not cands:
            cands = OptimizationEngine().generate_and_rank_candidates(
                spec, ncfg, shots=1024, seed=42, include_mitigation=True
            )
            st.session_state["repair_candidates"] = cands

        verifier = VerificationEngine()
        results = []
        progress = st.progress(0.0)
        for idx, cand in enumerate(cands):
            rep = verifier.verify_candidate(
                baseline_spec=spec,
                candidate_spec=cand.spec,
                noise_config=ncfg,
                postprocess_fn=cand.postprocess_fn,
                shots=1024,
                base_seed=2000 + idx * 50,
                num_seeds=int(n_seeds),
            )
            results.append((cand, rep))
            progress.progress((idx + 1) / len(cands))
        st.session_state["verification_audit"] = results

    if "verification_audit" in st.session_state:
        rows = []
        for cand, rep in st.session_state["verification_audit"]:
            s = rep.statistics
            rows.append(
                {
                    "Candidate": cand.candidate_name,
                    "Status": rep.status,
                    "Equivalence": "PASS" if rep.equivalence.passed else "FAIL",
                    "F_proc": round(rep.equivalence.process_fidelity, 8),
                    "TV Delta": round(s.tv_delta_mean, 4) if s else None,
                    "p-value": round(s.p_value_ttest, 5) if s else None,
                    "Held-Out Noise": s.heldout_noise_label if s else "-",
                    "Held-Out TV Delta": round(s.heldout_tv_delta_mean, 4) if s else None,
                    "Rationale": rep.rationale,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
