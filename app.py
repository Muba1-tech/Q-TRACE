"""Q-TRACE Streamlit Research Laboratory Application."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from dashboard import (
    render_causal_center,
    render_counterfactual,
    render_history,
    render_noise_observatory,
    render_overview,
    render_protocols_lab,
    render_quantum_lab,
    render_repair,
    render_reports,
    render_settings,
    render_verification,
)
from database.experiment_repository import ExperimentRepository


def main() -> None:
    settings = get_settings()
    st.set_page_config(
        page_title="Q-TRACE | Quantum Causal Reliability Lab",
        page_icon="⚛",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 18% 0%, #0f1c2e 0%, #070b12 52%, #05080f 100%);
            color: #e5edf7;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1220 0%, #070b12 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.16);
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(165deg, rgba(17, 24, 39, 0.95) 0%, rgba(12, 19, 32, 0.95) 100%);
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-top: 2px solid #00d4ff;
            border-radius: 10px;
            padding: 13px 15px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
        }
        div[data-testid="stMetricLabel"] {
            color: #94a3b8;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        div[data-testid="stMetricValue"] {
            color: #38bdf8;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-weight: 700;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: rgba(15, 23, 42, 0.65);
            padding: 6px;
            border-radius: 10px;
            border: 1px solid rgba(56, 189, 248, 0.15);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 7px;
            color: #94a3b8;
            font-weight: 600;
            padding: 7px 14px;
        }
        .stTabs [aria-selected="true"] {
            background-color: rgba(0, 212, 255, 0.14) !important;
            color: #00d4ff !important;
            border: 1px solid rgba(0, 212, 255, 0.35);
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #0284c7 0%, #00d4ff 100%);
            color: #04101c;
            font-weight: 700;
            border: none;
            border-radius: 8px;
            box-shadow: 0 4px 14px rgba(0, 212, 255, 0.25);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(56, 189, 248, 0.16);
            border-radius: 10px;
            overflow: hidden;
        }
        h1, h2, h3 {
            color: #f1f5f9;
            letter-spacing: -0.015em;
        }
        .qtrace-banner {
            background: linear-gradient(95deg, rgba(15, 23, 42, 0.96) 0%, rgba(16, 36, 58, 0.92) 60%, rgba(8, 51, 68, 0.65) 100%);
            border: 1px solid rgba(0, 212, 255, 0.25);
            border-left: 4px solid #00d4ff;
            border-radius: 12px;
            padding: 14px 20px;
            margin-bottom: 16px;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42);
        }
        .qtrace-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .qtrace-tagline {
            color: #22d3ee;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.84rem;
            margin-top: 4px;
        }
        .qtrace-pill {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            font-family: ui-monospace, monospace;
            background: rgba(0, 212, 255, 0.12);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.35);
            margin-right: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    repo = ExperimentRepository()

    with st.sidebar:
        st.markdown("## ⚛ Q-TRACE")
        st.caption("Causal Quantum Reliability & Autonomous Repair")
        nav = st.radio(
            "Navigation",
            [
                "Overview",
                "Quantum Laboratory",
                "Noise Observatory",
                "Causal Intelligence",
                "Counterfactual Explorer",
                "Autonomous Repair",
                "Scientific Verification",
                "Protocols & QML Lab",
                "Experiment History",
                "Research Reports",
                "Settings",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        active_id = st.session_state.get("active_experiment_id", "None")
        active_spec = st.session_state.get("active_spec")
        summary = repo.get_dashboard_summary()
        st.markdown(
            f"<span class='qtrace-pill'>EXPS: {summary['total_experiments']}</span>"
            f"<span class='qtrace-pill'>VERIFIED: {summary['improvements_verified']}</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"Active Exp: `{active_id}`")
        if active_spec is not None:
            st.caption(f"Circuit: `{active_spec.name}`")
        st.caption("Engine: Cirq 1.4 · PennyLane · Mitiq · Offline")

    st.markdown(
        f"""
        <div class="qtrace-banner">
            <div class="qtrace-title">
                ⚛ Q-TRACE &mdash; {settings.full_title}
            </div>
            <div class="qtrace-tagline">"{settings.tagline}"</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if nav == "Overview":
        render_overview(repo)
    elif nav == "Quantum Laboratory":
        render_quantum_lab(repo)
    elif nav == "Noise Observatory":
        render_noise_observatory(repo)
    elif nav == "Causal Intelligence":
        render_causal_center(repo)
    elif nav == "Counterfactual Explorer":
        render_counterfactual(repo)
    elif nav == "Autonomous Repair":
        render_repair(repo)
    elif nav == "Scientific Verification":
        render_verification(repo)
    elif nav == "Protocols & QML Lab":
        render_protocols_lab()
    elif nav == "Experiment History":
        render_history(repo)
    elif nav == "Research Reports":
        render_reports(repo)
    elif nav == "Settings":
        render_settings()


if __name__ == "__main__":
    main()
