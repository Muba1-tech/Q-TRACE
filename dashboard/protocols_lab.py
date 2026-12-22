"""Protocols, Cryptography & QML Reliability Lab (QRNG Auditor, BB84 QKD, Superdense, QML SVM)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.experiment_config import NoiseConfig, NoiseType
from core.protocols import (
    run_bb84_session,
    run_qrng_benchmark,
    run_superdense_messenger,
)
from core.qml_bench import run_quantum_kernel_reliability_benchmark


def render_protocols_lab() -> None:
    st.markdown("## Quantum Protocols, Cryptography & QML Reliability Lab")
    st.caption(
        "Explore true quantum entropy auditing, BB84 eavesdropper QBER detection, Superdense ASCII messaging, and Quantum Kernel SVM noise resilience."
    )

    tab_qrng, tab_bb84, tab_sdc, tab_qml = st.tabs(
        [
            "QRNG Entropy & Von Neumann",
            "BB84 QKD Eavesdropper Lab",
            "Superdense ASCII Messenger",
            "Quantum Kernel SVM Reliability",
        ]
    )

    with tab_qrng:
        st.caption(
            "Chronological shot streams audited with Shannon Entropy, Pearson Chi-Square, and Wald-Wolfowitz Runs tests."
        )
        c1, c2, c3, c4 = st.columns(4)
        nq = c1.slider("Parallel Qubits", 2, 8, 8, key="qrng_nq")
        shots = c2.number_input("Shots", 256, 4096, 1024, 256, key="qrng_shots")
        amp_d = c3.slider("Simulated T1 Bias", 0.0, 0.30, 0.14, 0.02, key="qrng_amp")
        ro_b = c4.slider("Readout 1->0 Bias", 0.0, 0.25, 0.10, 0.02, key="qrng_ro")

        if st.button("Run QRNG Statistical Audit & Von Neumann Debiasing", type="primary"):
            with st.spinner("Sampling chronological shots & executing statistical hypothesis suite..."):
                res = run_qrng_benchmark(
                    num_qubits=int(nq),
                    shots=int(shots),
                    biased_amp_damp=float(amp_d),
                    biased_readout=float(ro_b),
                    seed=42,
                )
            st.session_state["qrng_res"] = res

        if "qrng_res" in st.session_state:
            res = st.session_state["qrng_res"]
            rows = [res["ideal_audit"], res["noisy_audit"]]
            if res["debiased_audit"]:
                rows.append(res["debiased_audit"])
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("Von Neumann Retention", f"{res['retention_ratio']:.1%}")
            m2.metric("64-bit Debiased Hex Key", res["sample_hex_key_64bit"] or "N/A")
            m3.metric("Rejection-Sampled Dice (1-6)", str(res["sample_quantum_dice_rolls"][:6]))

    with tab_bb84:
        st.caption(
            "Simulates BB84 Z/X basis encoding, sifting, and Eve intercept-resend attacks against the 11% Shor-Preskill security bound."
        )
        b1, b2, b3 = st.columns(3)
        n_qkd = b1.slider("Qubits Transmitted (N)", 64, 512, 160, 32)
        p_eve = b2.slider("Eve Interception Rate (p_eve)", 0.0, 1.0, 0.50, 0.05)
        ch_noise = b3.slider("Natural Channel Noise", 0.0, 0.10, 0.01, 0.01)

        c_run, c_sweep = st.columns(2)
        if c_run.button("Run BB84 Key Exchange Session", type="primary"):
            out = run_bb84_session(
                num_qubits=int(n_qkd),
                p_eve=float(p_eve),
                channel_noise_prob=float(ch_noise),
                seed=42,
            )
            st.session_state["bb84_single"] = out

        if c_sweep.button("Sweep Eve Interception (0% -> 100%)"):
            sweep_rows = []
            for idx, pe in enumerate([0.0, 0.25, 0.50, 0.75, 1.0]):
                r = run_bb84_session(
                    num_qubits=140,
                    p_eve=pe,
                    channel_noise_prob=float(ch_noise),
                    seed=100 + idx,
                )
                sweep_rows.append({"p_eve": pe, "qber": r["qber"], "verdict": r["verdict"]})
            st.session_state["bb84_sweep"] = pd.DataFrame(sweep_rows)

        if "bb84_single" in st.session_state:
            out = st.session_state["bb84_single"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Sifted Key Bits", out["sifted_key_length"])
            k2.metric("Final Key Bits", out["final_key_length"])
            k3.metric("Measured QBER", f"{out['qber']:.1%}")
            k4.metric("Security Verdict", "SAFE" if out["verdict"].startswith("SAFE") else "ABORT")
            if out["verdict"].startswith("ABORT"):
                st.error(f"INTRUSION ALERT: QBER ({out['qber']:.1%}) exceeds 11% Shor-Preskill threshold!")
            else:
                st.success(f"Key verified! Agreement={out['final_key_agreement']:.1%} | Key preview: `{out['alice_key_preview']}`")

        if "bb84_sweep" in st.session_state:
            df_sw = st.session_state["bb84_sweep"]
            fig = go.Figure()
            fig.add_hline(y=0.11, line_dash="dash", line_color="#ef4444", annotation_text="11% Shor-Preskill Security Limit")
            fig.add_trace(
                go.Scatter(
                    x=df_sw["p_eve"], y=df_sw["qber"], mode="lines+markers",
                    line=dict(color="#00d4ff", width=2.5), marker=dict(size=9), name="Measured QBER",
                )
            )
            fig.update_layout(
                title=dict(text="BB84 QBER vs Eavesdropper Interception Rate", font=dict(color="#e5edf7")),
                plot_bgcolor="#0b0f17", paper_bgcolor="#111827", font=dict(color="#e5edf7"),
                xaxis=dict(title="p_eve", gridcolor="#1e293b"),
                yaxis=dict(title="QBER", gridcolor="#1e293b", range=[0, 0.35]),
                height=340,
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab_sdc:
        st.caption("Transmit classical ASCII text at 2 classical bits per physical qubit using shared Bell entanglement.")
        s1, s2, s3 = st.columns([2, 1, 1])
        msg_txt = s1.text_input("Secret ASCII Phrase", value="QTRACE", max_chars=24)
        sdc_noise = s2.slider("Channel Depolarizing", 0.0, 0.15, 0.02, 0.01)
        sdc_eve = s3.checkbox("Eve Intercepts Flying Qubit", value=False)
        if st.button("Transmit via Superdense Coding", type="primary"):
            nc = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=float(sdc_noise), measurement_prob=0.0)
            res = run_superdense_messenger(msg_txt, noise_config=nc, eve_intercept=sdc_eve, seed=42)
            st.session_state["sdc_res"] = res

        if "sdc_res" in st.session_state:
            r = st.session_state["sdc_res"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Decoded Text", r["decoded_text"])
            m2.metric("Qubits Sent", r["qubits_transmitted"])
            m3.metric("Classical Bits", r["classical_bits_conveyed"])
            m4.metric("Bit Error Rate", f"{r['bit_error_rate']:.2%}")

    with tab_qml:
        st.caption("Benchmarks ZZ-FeatureMap Quantum Kernel SVM on non-linear Moons data: Ideal vs Noisy vs Readout-Mitigated.")
        q1, q2 = st.columns(2)
        qml_noise = q1.slider("Hardware Noise Strength", 0.01, 0.20, 0.06, 0.01, key="qml_ns")
        qml_shots = q2.number_input("Overlap Shots / Entry", 64, 1024, 128, 64, key="qml_sh")
        if st.button("Run Quantum Kernel SVM Reliability Benchmark", type="primary"):
            nc = NoiseConfig.from_preset(NoiseType.COMPOSITE, strength=float(qml_noise))
            with st.spinner("Evaluating Ideal, Noisy, and Mitigated Quantum Gram Matrices..."):
                qres = run_quantum_kernel_reliability_benchmark(
                    nc, n_samples=24, shots_per_entry=int(qml_shots), seed=42
                )
            st.session_state["qml_res"] = qres

        if "qml_res" in st.session_state:
            qr = st.session_state["qml_res"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ideal Test Acc", f"{qr.ideal_test_acc:.1%}")
            c2.metric("Noisy Test Acc", f"{qr.noisy_test_acc:.1%}")
            c3.metric("Mitigated Test Acc", f"{qr.mitigated_test_acc:.1%}")
            c4.metric("Kernel MAE (Noisy -> Mitigated)", f"{qr.kernel_mae_noisy:.3f} -> {qr.kernel_mae_mitigated:.3f}")
