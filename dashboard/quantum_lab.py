"""Module 1: Quantum Laboratory — circuit builder, QPU Digital Twin routing, Pauli observables & simulation."""

from __future__ import annotations

import json
import cirq
import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from core.backend_adapter import circuit_to_qasm3
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import (
    build_circuit_from_gate_list,
    build_example_circuit,
    circuit_to_qasm2,
    parse_qasm2_safe,
    strip_measurements,
)
from core.clifford_fastpath import (
    build_scalable_ghz_clifford,
    build_scalable_qec_repetition_clifford,
    run_clifford_fastpath,
)
from core.custom_statevector_engine import (
    TensorEngine,
    benchmark_kronecker_vs_tensor,
    cirq_to_simple_circuit,
)
from core.experiment_manager import ExperimentManager
from core.hardware_twin import (
    get_qpu_profile,
    inject_hardware_noise,
    list_qpu_profiles,
    route_circuit_to_topology,
)
from core.metrics import evaluate_distribution_metrics
from core.observables import evaluate_pauli_observable
from core.quantum_simulator import QuantumSimulator
from database.experiment_repository import ExperimentRepository
from visualization.bloch_visualizer import (
    compute_bloch_vectors_for_circuit,
    plot_bloch_sphere_plotly,
)
from visualization.circuit_visualizer import plot_circuit_plotly
from visualization.noise_charts import plot_distribution_comparison


def _plot_qpu_coupling_graph(profile) -> go.Figure:
    g = profile.coupling_graph()
    pos = nx.spring_layout(g, seed=42)
    fig = go.Figure()
    for u, v, data in g.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        err = data["error_2q"]
        color = "#ef4444" if err >= 0.03 else ("#f59e0b" if err >= 0.015 else "#00d4ff")
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=color, width=3.2),
                hovertext=f"Coupler q{u}-q{v}: 2Q err={err:.3f}",
                hoverinfo="text",
                showlegend=False,
            )
        )
    xs = [pos[n][0] for n in g.nodes()]
    ys = [pos[n][1] for n in g.nodes()]
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=24, color="#111827", line=dict(color="#00d4ff", width=2.5)),
            text=[f"q{n}" for n in g.nodes()],
            textfont=dict(color="#e5edf7", size=11),
            hovertext=[
                f"q{n}: T1={profile.t1_us[n]}us, T2={profile.t2_us[n]}us, RO={profile.readout_error[n]:.3f}"
                for n in g.nodes()
            ],
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=dict(text=f"QPU Coupling Map: {profile.name}", font=dict(color="#e5edf7", size=14)),
        plot_bgcolor="#0b0f17",
        paper_bgcolor="#111827",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=300,
        margin=dict(l=15, r=15, t=45, b=15),
    )
    return fig


def render_quantum_lab(repo: ExperimentRepository) -> None:
    st.markdown("## Module 1: Quantum Laboratory")
    st.caption(
        "Build circuits, inspect gate dependencies, test heterogeneous QPU digital twins, and measure Pauli stabilizer observables."
    )

    input_mode = st.radio(
        "Circuit Input Mode",
        ["Example Algorithms", "Structured Gate Builder", "OpenQASM 2.0 Import"],
        horizontal=True,
    )

    spec = None
    if input_mode == "Example Algorithms":
        c1, c2, c3 = st.columns(3)
        alg = c1.selectbox(
            "Select Reference Algorithm",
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
        )
        max_q = 4 if alg == SupportedAlgorithm.GROVER_SEARCH.value else 6
        nq = c2.slider("Number of Qubits (scalable circuits)", 2, max_q, 3)
        redundant = c3.checkbox("Include Redundant Gates", value=False)
        spec = build_example_circuit(alg, num_qubits=nq, redundant_pattern=redundant)

    elif input_mode == "Structured Gate Builder":
        c1, c2 = st.columns([1, 3])
        nq = c1.number_input("Qubits", min_value=1, max_value=8, value=2)
        default_gates = json.dumps(
            [
                {"gate": "h", "qubits": [0]},
                {"gate": "x", "qubits": [1]},
                {"gate": "x", "qubits": [1]},
                {"gate": "cx", "qubits": [0, 1]},
            ],
            indent=2,
        )
        gate_json = c2.text_area("Gate Sequence (JSON)", value=default_gates, height=160)
        try:
            gates = json.loads(gate_json)
            spec = build_circuit_from_gate_list(int(nq), gates, name="Custom Gate Circuit")
        except Exception as exc:
            st.error(f"Invalid gate specification: {exc}")

    else:
        sample_qasm = circuit_to_qasm2(build_example_circuit(SupportedAlgorithm.BELL_STATE).circuit)
        qasm_in = st.text_area("OpenQASM 2.0 Source", value=sample_qasm, height=180)
        try:
            spec = parse_qasm2_safe(qasm_in, name="Imported QASM Circuit")
        except Exception as exc:
            st.error(f"Safe QASM Parser Error: {exc}")

    if spec is None:
        return

    st.session_state["active_spec"] = spec
    analysis = analyze_circuit(spec.circuit)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Qubits", analysis.num_qubits)
    m2.metric("Circuit Depth", analysis.circuit_depth)
    m3.metric("Gate Count", analysis.gate_count)
    m4.metric("2Q Gates", analysis.two_qubit_gate_count)
    m5.metric("Entangling Ratio", f"{analysis.entangling_ratio:.2f}")

    tab_sim, tab_hw, tab_obs, tab_bloch, tab_cliff = st.tabs(
        [
            "Ideal vs Noisy Simulation",
            "Hardware QPU Digital Twin",
            "Pauli Observables & Stabilizers",
            "3D Bloch Sphere & NumPy Engine",
            "Large-Scale Clifford Lab (12-40Q)",
        ]
    )

    with tab_sim:
        st.plotly_chart(plot_circuit_plotly(spec.circuit, title=f"Circuit Diagram: {spec.name}"), use_container_width=True)

        with st.expander("Structural Dependencies, Gate Counts, OpenQASM 2.0 & OpenQASM 3.0"):
            col_a, col_b, col_c = st.columns(3)
            col_a.json({"gate_type_counts": analysis.gate_type_counts, "opportunities": analysis.optimization_opportunities})
            col_b.caption("OpenQASM 2.0")
            col_b.code(circuit_to_qasm2(spec.circuit), language="text")
            col_c.caption("OpenQASM 3.0 (IBM Portable)")
            col_c.code(circuit_to_qasm3(spec.circuit), language="text")

        s1, s2, s3, s4 = st.columns(4)
        ntype = s1.selectbox("Noise Model", [n.value for n in NoiseType], index=3)
        strength = s2.slider("Noise Strength", 0.0, 0.30, 0.05, 0.01)
        shots = s3.number_input("Shots", min_value=100, max_value=20000, value=2048, step=256)
        seed = s4.number_input("Seed", min_value=0, max_value=999999, value=42)

        col_run, col_pl = st.columns([1, 1])
        if col_run.button("Run Simulation & Save Experiment", type="primary"):
            ncfg = NoiseConfig.from_preset(NoiseType(ntype), strength=strength)
            mgr = ExperimentManager(repository=repo)
            with st.spinner("Executing ideal and density-matrix noisy simulations..."):
                executed = mgr.run_baseline_experiment(spec, ncfg, shots=int(shots), seed=int(seed), persist=True)
            st.session_state["active_experiment_id"] = executed.experiment_id
            st.session_state["active_noise"] = ncfg
            st.session_state["last_lab_run"] = executed

        if col_pl.button("Cross-Check Ideal Output with PennyLane"):
            if analysis.num_qubits <= 6:
                sim = QuantumSimulator()
                pl_probs = sim.cross_check_pennylane_ideal(spec.circuit)
                st.success("PennyLane `default.qubit` exact ideal probabilities verified:")
                st.json(pl_probs)
            else:
                st.warning("PennyLane cross-check is bounded to <= 6 qubits.")

        if "last_lab_run" in st.session_state:
            ex = st.session_state["last_lab_run"]
            mm = ex.metrics
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("TV Distance", f"{mm.tv_distance:.4f}")
            k2.metric("Hellinger", f"{mm.hellinger_distance:.4f}")
            k3.metric("Classical Fidelity", f"{mm.classical_fidelity:.4f}")
            k4.metric("Success (Ideal -> Noisy)", f"{mm.success_probability_ideal:.3f} -> {mm.success_probability_noisy:.3f}")
            k5.metric("Severity", mm.failure_severity)

            st.plotly_chart(
                plot_distribution_comparison(
                    ex.ideal_result.probabilities,
                    ex.noisy_result.probabilities,
                    title=f"Distribution Comparison ({ex.experiment_id})",
                ),
                use_container_width=True,
            )

    with tab_hw:
        st.caption("Route the circuit onto a synthetic heavy-hex or grid topology with heterogeneous T1/T2, coupler errors, and coherent drift.")
        p_name = st.selectbox("Select Offline QPU Digital Twin", list_qpu_profiles())
        profile = get_qpu_profile(p_name)
        inc_drift = st.checkbox("Include Coherent Over-Rotation & ZZ Drift", value=True)
        st.plotly_chart(_plot_qpu_coupling_graph(profile), use_container_width=True)

        if analysis.num_qubits > profile.num_qubits:
            st.warning(f"Active circuit uses {analysis.num_qubits} qubits; select a larger QPU profile.")
        elif st.button("Route & Simulate on QPU Digital Twin", type="primary"):
            sim = QuantumSimulator()
            ideal_r = sim.run_ideal(spec.circuit, shots=1024, seed=42)
            routed_qc, route_stats = route_circuit_to_topology(spec.circuit, profile)
            hw_noisy_qc = inject_hardware_noise(routed_qc, profile, include_coherent_drift=inc_drift)
            dm_sim = cirq.DensityMatrixSimulator(seed=42)
            res = dm_sim.run(hw_noisy_qc, repetitions=1024)
            hw_counts = sim._result_to_counts(res, key="m", width=len(spec.circuit.all_qubits()) if not any(cirq.is_measurement(op) for op in spec.circuit.all_operations()) else len(next(op.qubits for op in spec.circuit.all_operations() if cirq.is_measurement(op))))
            hw_metrics = evaluate_distribution_metrics(
                ideal_r.counts, hw_counts, spec.expected_outcomes or None, spec.get_success_predicate()
            )
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("SWAPs Inserted", route_stats["swaps_inserted"])
            r2.metric("Routed Depth", route_stats["routed_depth"])
            r3.metric("Hardware TV Distance", f"{hw_metrics.tv_distance:.4f}")
            r4.metric("Hardware Success", f"{hw_metrics.success_probability_noisy:.4f}")
            from core.metrics import normalize_counts
            st.plotly_chart(
                plot_distribution_comparison(
                    ideal_r.probabilities,
                    normalize_counts(hw_counts),
                    title=f"QPU Digital Twin Impact ({profile.name})",
                ),
                use_container_width=True,
            )

    with tab_obs:
        st.caption("Evaluate rotated-basis Pauli expectations (<XX>, <ZZ>, Ising Hamiltonian) to expose pure phase decoherence.")
        obs_preset = st.selectbox(
            "Observable / Witness",
            ["stabilizer_xx_zz", "transverse_ising", "z_magnetization"],
        )
        ncfg_obs = st.session_state.get("active_noise") or NoiseConfig.from_preset(
            NoiseType.PHASE_FLIP, strength=0.08
        )
        if st.button("Measure Pauli Expectations", type="primary"):
            ev = evaluate_pauli_observable(spec.circuit, ncfg_obs, observable_preset=obs_preset, shots=1024, seed=42)
            o1, o2, o3 = st.columns(3)
            o1.metric("Ideal <H>", f"{ev.ideal_energy:+.4f}")
            o2.metric("Noisy <H>", f"{ev.noisy_energy:+.4f}")
            o3.metric("Expectation Error |Δ<H>|", f"{ev.abs_error:.4f}")
            st.dataframe(
                pd.DataFrame([t.__dict__ for t in ev.terms]),
                use_container_width=True,
                hide_index=True,
            )

    with tab_bloch:
        st.caption(
            "Inspect reduced single-qubit Bloch vectors (ideal vs noise-shrunk mixed states) and certify our from-scratch pure-NumPy TensorEngine against Cirq."
        )
        ncfg_bloch = st.session_state.get("active_noise") or NoiseConfig.from_preset(
            NoiseType.COMPOSITE, strength=0.06
        )
        col_b1, col_b2 = st.columns([1, 2])
        q_sel = col_b1.selectbox("Inspect Qubit Bloch Sphere", list(range(analysis.num_qubits)))

        if analysis.num_qubits <= 8:
            bvecs = compute_bloch_vectors_for_circuit(spec.circuit, noise_config=ncfg_bloch)
            row_q = bvecs[q_sel]
            ideal_v = (float(row_q["ideal_x"]), float(row_q["ideal_y"]), float(row_q["ideal_z"]))
            noisy_v = (
                (float(row_q["noisy_x"]), float(row_q["noisy_y"]), float(row_q["noisy_z"]))
                if "noisy_x" in row_q
                else None
            )
            col_b2.plotly_chart(
                plot_bloch_sphere_plotly(ideal_v, noisy_v, qubit_idx=q_sel),
                use_container_width=True,
            )
            col_b1.metric("Ideal Purity Radius |r|", f"{row_q['ideal_purity_radius']:.4f}")
            if "noisy_purity_radius" in row_q:
                col_b1.metric("Noisy Purity Radius |r|", f"{row_q['noisy_purity_radius']:.4f}")

            if col_b1.button("Certify NumPy TensorEngine vs Cirq"):
                import numpy as np
                body = strip_measurements(spec.circuit)
                qs = sorted(body.all_qubits())
                psi_custom = TensorEngine().simulate(cirq_to_simple_circuit(body))
                psi_cirq = cirq.Simulator(dtype=np.complex128).simulate(body, qubit_order=qs).final_state_vector
                fid = float(abs(np.vdot(psi_custom, psi_cirq)) ** 2)
                col_b1.success(f"Exact State Fidelity: {fid:.12f}")
        else:
            st.warning("Bloch sphere partial-trace preview capped at <= 8 qubits.")

        st.markdown("#### From-Scratch Engine Scaling: Kronecker O(2^2n) vs Tensor Contraction O(2^n)")
        if st.button("Run Kronecker vs Tensor Contraction Benchmark (n = 2..10)"):
            rows = benchmark_kronecker_vs_tensor(qubit_counts=(2, 4, 6, 8, 10), depth=8)
            st.session_state["np_bench"] = pd.DataFrame(rows)
        if "np_bench" in st.session_state:
            df_np = st.session_state["np_bench"]
            st.dataframe(df_np, use_container_width=True, hide_index=True)

    with tab_cliff:
        st.caption(
            "Polynomial-time stabilizer tableau simulation (Cirq CliffordSimulator) scaling to 40+ qubits with Pauli noise."
        )
        cl1, cl2, cl3 = st.columns(3)
        cl_type = cl1.selectbox("Scalable Clifford Family", ["GHZ Entanglement Chain", "Multi-Block QEC Syndrome (5Q/block)"])
        cl_n = cl2.slider("Qubits / Blocks", 10, 40, 24, 2) if cl_type == "GHZ Entanglement Chain" else cl2.slider("Code Blocks (x5 Qubits)", 2, 8, 5, 1)
        cl_p = cl3.slider("Pauli Depolarizing / Readout Noise", 0.0, 0.03, 0.005, 0.001)
        if st.button("Execute Large-Scale Clifford Simulation", type="primary"):
            if cl_type == "GHZ Entanglement Chain":
                c_circ = build_scalable_ghz_clifford(cl_n)
                exp_set = None
            else:
                c_circ = build_scalable_qec_repetition_clifford(cl_n)
                exp_set = {"11100" * cl_n}
            c_noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=float(cl_p), measurement_prob=float(cl_p))
            cres = run_clifford_fastpath(c_circ, noise_config=c_noise, shots=512, seed=42, expected_outcomes=exp_set)
            st.session_state["cliff_res"] = cres

        if "cliff_res" in st.session_state:
            cr = st.session_state["cliff_res"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Simulated Qubits", cr.num_qubits)
            m2.metric("Runtime", f"{cr.elapsed_ms:.2f} ms")
            m3.metric("Success Probability", f"{cr.success_probability:.3f}")
            m4.metric("Unique Bitstrings", len(cr.counts))
