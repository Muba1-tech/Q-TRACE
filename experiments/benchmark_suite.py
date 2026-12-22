"""Reproducible Q-TRACE experimental benchmarking suite across core, QEC/QAOA/Sudoku, QPU Twin, Clifford 30Q & QML."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import cirq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents.orchestrator import QTraceOrchestrator
from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from config.settings import get_settings
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import build_example_circuit
from core.clifford_fastpath import build_scalable_ghz_clifford, run_clifford_fastpath
from core.hardware_twin import get_qpu_profile, inject_hardware_noise, route_circuit_to_topology
from core.metrics import evaluate_distribution_metrics, normalize_counts
from core.qml_bench import run_quantum_kernel_reliability_benchmark
from core.quantum_simulator import QuantumSimulator
from database.experiment_repository import ExperimentRepository
from intelligence.optimization_engine import OptimizationEngine
from mitigation.dynamical_decoupling import apply_dynamical_decoupling
from mitigation.mitigation_manager import MitigationManager
from verification.statistical_validation import build_heldout_noise_config


def run_benchmark_suite(config_path: Path | None = None, persist_db: bool = True) -> pd.DataFrame:
    """Execute actual simulations comparing Original, Noisy, Optimized, Mitigated, and Hybrid circuits."""
    settings = get_settings()
    if config_path is None:
        config_path = Path(__file__).resolve().parent / "experiment_configs" / "default_benchmark.json"

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    shots = int(cfg.get("shots", 1024))
    seed = int(cfg.get("seed", 42))
    noise_cfg = NoiseConfig.from_preset(
        NoiseType(cfg.get("noise_type", "composite")),
        strength=float(cfg.get("noise_strength", 0.05)),
    )
    heldout_cfg = build_heldout_noise_config(noise_cfg)

    sim = QuantumSimulator()
    opt_engine = OptimizationEngine(simulator=sim)
    mit_manager = MitigationManager(simulator=sim)
    repo = ExperimentRepository() if persist_db else None

    records: List[Dict[str, Any]] = []

    for idx, entry in enumerate(cfg["algorithms"]):
        alg = entry["algorithm"]
        nq = int(entry.get("num_qubits", 3))
        redundant = bool(entry.get("redundant_pattern", True))
        spec = build_example_circuit(alg, num_qubits=nq, redundant_pattern=redundant)
        base_an = analyze_circuit(spec.circuit)

        # A. Original Ideal
        t0 = time.perf_counter()
        ideal_res = sim.run_ideal(spec.circuit, shots=shots, seed=seed + idx)
        ideal_m = evaluate_distribution_metrics(
            ideal_res.counts, ideal_res.counts, spec.expected_outcomes or None, spec.get_success_predicate()
        )
        records.append({
            "algorithm": alg,
            "variant": "A_Ideal_Original",
            "tv_distance": ideal_m.tv_distance,
            "hellinger_distance": ideal_m.hellinger_distance,
            "success_probability": ideal_m.success_probability_noisy,
            "circuit_depth": base_an.circuit_depth,
            "gate_count": base_an.gate_count,
            "sim_time_ms": (time.perf_counter() - t0) * 1000.0,
            "mitigation_overhead_shots": 0,
            "heldout_tv": 0.0,
        })

        # B. Noisy Original
        t0 = time.perf_counter()
        noisy_res = sim.run_noisy(spec.circuit, noise_cfg, shots=shots, seed=seed + idx)
        noisy_m = evaluate_distribution_metrics(
            ideal_res.counts, noisy_res.counts, spec.expected_outcomes or None, spec.get_success_predicate()
        )
        held_orig = sim.run_noisy(spec.circuit, heldout_cfg, shots=shots, seed=seed + 500 + idx)
        held_orig_m = evaluate_distribution_metrics(
            ideal_res.counts, held_orig.counts, spec.expected_outcomes or None, spec.get_success_predicate()
        )
        records.append({
            "algorithm": alg,
            "variant": "B_Noisy_Original",
            "tv_distance": noisy_m.tv_distance,
            "hellinger_distance": noisy_m.hellinger_distance,
            "success_probability": noisy_m.success_probability_noisy,
            "circuit_depth": base_an.circuit_depth,
            "gate_count": base_an.gate_count,
            "sim_time_ms": (time.perf_counter() - t0) * 1000.0,
            "mitigation_overhead_shots": 0,
            "heldout_tv": held_orig_m.tv_distance,
        })

        # C. Structurally Optimized (Equivalence-Verified)
        cands = opt_engine.generate_and_rank_candidates(
            spec, noise_cfg, shots=shots, seed=seed + idx, include_mitigation=True
        )
        structural_cands = [c for c in cands if c.equivalence_passed and c.mitigation_mode is None]
        best_struct = structural_cands[0] if structural_cands else None
        if best_struct is not None:
            t_opt = time.perf_counter()
            _ = sim.run_noisy(best_struct.spec.circuit, noise_cfg, shots=shots, seed=seed + idx)
            opt_ms = (time.perf_counter() - t_opt) * 1000.0
            held_opt = sim.run_noisy(best_struct.spec.circuit, heldout_cfg, shots=shots, seed=seed + 500 + idx)
            held_opt_m = evaluate_distribution_metrics(
                ideal_res.counts, held_opt.counts, spec.expected_outcomes or None, spec.get_success_predicate()
            )
            records.append({
                "algorithm": alg,
                "variant": "C_Optimized_Structural",
                "tv_distance": best_struct.metrics.tv_distance,
                "hellinger_distance": best_struct.metrics.hellinger_distance,
                "success_probability": best_struct.metrics.success_probability_noisy,
                "circuit_depth": best_struct.analysis.circuit_depth,
                "gate_count": best_struct.analysis.gate_count,
                "sim_time_ms": opt_ms,
                "mitigation_overhead_shots": 0,
                "heldout_tv": held_opt_m.tv_distance,
            })

        # D. Error-Mitigated Original
        mit_evals = mit_manager.evaluate_all_methods(spec, noise_cfg, shots=shots, seed=seed + idx)
        best_mit = mit_evals[0]
        records.append({
            "algorithm": alg,
            "variant": "D_Error_Mitigated",
            "tv_distance": best_mit.mitigated_metrics.tv_distance,
            "hellinger_distance": best_mit.mitigated_metrics.hellinger_distance,
            "success_probability": best_mit.mitigated_metrics.success_probability_noisy,
            "circuit_depth": base_an.circuit_depth,
            "gate_count": base_an.gate_count,
            "sim_time_ms": best_mit.time_overhead_ms,
            "mitigation_overhead_shots": best_mit.shots_overhead,
            "heldout_tv": held_orig_m.tv_distance,
        })

        # E. Optimized + Mitigated Hybrid
        hybrid_cands = [c for c in cands if c.equivalence_passed and c.mitigation_mode is not None]
        best_hybrid = hybrid_cands[0] if hybrid_cands else None
        if best_hybrid is not None:
            held_hyb_noisy = sim.run_noisy(best_hybrid.spec.circuit, heldout_cfg, shots=shots, seed=seed + 500 + idx)
            if best_hybrid.postprocess_fn is not None:
                held_probs = best_hybrid.postprocess_fn(
                    best_hybrid.spec.circuit, held_hyb_noisy.counts, heldout_cfg, seed + 500 + idx
                )
            else:
                held_probs = held_hyb_noisy.probabilities
            held_hyb_m = evaluate_distribution_metrics(
                ideal_res.counts, held_probs, spec.expected_outcomes or None, spec.get_success_predicate()
            )
            records.append({
                "algorithm": alg,
                "variant": "E_Optimized_And_Mitigated",
                "tv_distance": best_hybrid.metrics.tv_distance,
                "hellinger_distance": best_hybrid.metrics.hellinger_distance,
                "success_probability": best_hybrid.metrics.success_probability_noisy,
                "circuit_depth": best_hybrid.analysis.circuit_depth,
                "gate_count": best_hybrid.analysis.gate_count,
                "sim_time_ms": best_mit.time_overhead_ms,
                "mitigation_overhead_shots": int(round((best_hybrid.execution_cost_ratio - 1.0) * shots)),
                "heldout_tv": held_hyb_m.tv_distance,
            })

        if persist_db and repo is not None:
            orch = QTraceOrchestrator(simulator=sim, repository=repo)
            orch.run_full_pipeline(
                spec,
                noise_cfg,
                shots=shots,
                seed=seed + idx,
                num_verification_seeds=3,
                persist=True,
                experiment_kind="benchmark",
                notes="Automated reproducible benchmark run",
            )

    df = pd.DataFrame(records)
    out_dir = settings.benchmark_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "benchmark_summary.csv", index=False)
    with open(out_dir / "benchmark_raw.json", "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    _save_benchmark_chart(df, out_dir / "benchmark_comparison.png")
    return df


def run_extended_research_benchmark(shots: int = 256, seed: int = 42) -> Dict[str, Any]:
    """Execute extended benchmark: QPU Digital Twin routing, DD, 30Q Clifford, and QML Kernel SVM."""
    settings = get_settings()
    out_dir = settings.benchmark_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = QuantumSimulator()
    profile = get_qpu_profile("ibm_5q_heavy_hex_slice")

    hw_rows: List[Dict[str, Any]] = []
    for alg in [
        SupportedAlgorithm.BELL_STATE.value,
        SupportedAlgorithm.GHZ_STATE.value,
        SupportedAlgorithm.QAOA_MAXCUT.value,
        SupportedAlgorithm.QEC_REPETITION.value,
    ]:
        spec = build_example_circuit(alg, num_qubits=3, redundant_pattern=False)
        ideal_res = sim.run_ideal(spec.circuit, shots=shots, seed=seed)
        routed, r_stats = route_circuit_to_topology(spec.circuit, profile)
        hw_c = inject_hardware_noise(routed, profile, include_coherent_drift=True)
        dm = cirq.DensityMatrixSimulator(seed=seed)
        res_hw = dm.run(hw_c, repetitions=shots)
        m_width = len(next(op.qubits for op in routed.all_operations() if cirq.is_measurement(op)))
        cnts_hw = sim._result_to_counts(res_hw, key="m", width=m_width)
        m_hw = evaluate_distribution_metrics(ideal_res.counts, cnts_hw, spec.expected_outcomes or None, spec.get_success_predicate())

        # With CPMG Dynamical Decoupling before routing
        dd_qc = apply_dynamical_decoupling(spec.circuit, sequence="cpmg")
        routed_dd, _ = route_circuit_to_topology(dd_qc, profile)
        hw_dd = inject_hardware_noise(routed_dd, profile, include_coherent_drift=True)
        res_dd = dm.run(hw_dd, repetitions=shots)
        cnts_dd = sim._result_to_counts(res_dd, key="m", width=m_width)
        m_dd = evaluate_distribution_metrics(ideal_res.counts, cnts_dd, spec.expected_outcomes or None, spec.get_success_predicate())

        hw_rows.append({
            "algorithm": alg,
            "qpu_profile": profile.name,
            "swaps_inserted": r_stats["swaps_inserted"],
            "routed_tv": m_hw.tv_distance,
            "routed_dd_tv": m_dd.tv_distance,
            "routed_success": m_hw.success_probability_noisy,
            "routed_dd_success": m_dd.success_probability_noisy,
        })

    # 30-qubit Clifford scale check
    cliff_rows: List[Dict[str, Any]] = []
    c_noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.005, measurement_prob=0.005)
    for nq in (10, 20, 30):
        c_qc = build_scalable_ghz_clifford(nq)
        c_res = run_clifford_fastpath(c_qc, noise_config=c_noise, shots=shots, seed=seed)
        cliff_rows.append({
            "num_qubits": nq,
            "success_probability": c_res.success_probability,
            "elapsed_ms": c_res.elapsed_ms,
        })

    # QML Kernel SVM reliability check
    qml_res = run_quantum_kernel_reliability_benchmark(
        NoiseConfig.from_preset(NoiseType.COMPOSITE, strength=0.05),
        n_samples=18,
        shots_per_entry=128,
        seed=seed,
    )

    df_hw = pd.DataFrame(hw_rows)
    df_hw.to_csv(out_dir / "extended_hardware_benchmark.csv", index=False)
    summary = {
        "hardware_twin": hw_rows,
        "clifford_30q": cliff_rows,
        "qml_kernel_svm": qml_res.to_dict(),
    }
    with open(out_dir / "extended_benchmark.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def run_compiler_baseline_comparison(shots: int = 512, seed: int = 42) -> pd.DataFrame:
    """Compare Unoptimized Noisy vs Standard Cirq Compiler Only vs Q-TRACE CCQRE Verified Repair."""
    settings = get_settings()
    out_dir = settings.benchmark_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = QuantumSimulator()
    opt = OptimizationEngine(simulator=sim)
    ncfg = NoiseConfig.from_preset(NoiseType.COMPOSITE, strength=0.05)

    rows: List[Dict[str, Any]] = []
    for idx, alg in enumerate([
        SupportedAlgorithm.BELL_STATE.value,
        SupportedAlgorithm.GHZ_STATE.value,
        SupportedAlgorithm.DEUTSCH_JOZSA.value,
        SupportedAlgorithm.QFT.value,
        SupportedAlgorithm.QAOA_MAXCUT.value,
    ]):
        spec = build_example_circuit(alg, num_qubits=3, redundant_pattern=True)
        ideal = sim.run_ideal(spec.circuit, shots=shots, seed=seed + idx)
        noisy = sim.run_noisy(spec.circuit, ncfg, shots=shots, seed=seed + idx)
        m_base = evaluate_distribution_metrics(ideal.counts, noisy.counts, spec.expected_outcomes or None, spec.get_success_predicate())

        cands = opt.generate_and_rank_candidates(spec, ncfg, shots=shots, seed=seed + idx, include_mitigation=True)
        compiler_only = next((c for c in cands if c.strategy == "noise_aware_compilation"), cands[0])
        qtrace_best = cands[0]

        rows.append({
            "algorithm": alg,
            "baseline_noisy_tv": m_base.tv_distance,
            "standard_compiler_tv": compiler_only.metrics.tv_distance,
            "qtrace_ccqre_tv": qtrace_best.metrics.tv_distance,
            "baseline_success": m_base.success_probability_noisy,
            "standard_compiler_success": compiler_only.metrics.success_probability_noisy,
            "qtrace_ccqre_success": qtrace_best.metrics.success_probability_noisy,
            "gates_before": analyze_circuit(spec.circuit).gate_count,
            "gates_after": qtrace_best.analysis.gate_count,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "compiler_vs_qtrace.csv", index=False)
    return df


def _save_benchmark_chart(df: pd.DataFrame, out_path: Path) -> None:
    algs = list(df["algorithm"].unique())
    variants = ["B_Noisy_Original", "C_Optimized_Structural", "D_Error_Mitigated", "E_Optimized_And_Mitigated"]
    colors = ["#ef4444", "#f59e0b", "#3b82f6", "#10b981"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes:
        ax.set_facecolor("#0b0f17")

    x = np.arange(len(algs))
    width = 0.19

    for i, var in enumerate(variants):
        sub = df[df["variant"] == var].set_index("algorithm")
        tv_vals = [float(sub.loc[a, "tv_distance"]) if a in sub.index else 0.0 for a in algs]
        succ_vals = [float(sub.loc[a, "success_probability"]) if a in sub.index else 0.0 for a in algs]
        axes[0].bar(x + (i - 1.5) * width, tv_vals, width, label=var, color=colors[i])
        axes[1].bar(x + (i - 1.5) * width, succ_vals, width, label=var, color=colors[i])

    for ax, ylabel, title in [
        (axes[0], "TV Distance (Lower = Better)", "Benchmark TV Distance Across Algorithms"),
        (axes[1], "Success Probability (Higher = Better)", "Benchmark Success Probability Across Algorithms"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([a.replace("_", "\n") for a in algs], color="#e5edf7", fontsize=8.5)
        ax.tick_params(axis="y", colors="#e5edf7")
        ax.set_ylabel(ylabel, color="#e5edf7")
        ax.set_title(title, color="#e5edf7", fontsize=11)
        ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.6)
        ax.legend(facecolor="#111827", edgecolor="#334155", labelcolor="#e5edf7", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="#0b0f17")
    plt.close(fig)


if __name__ == "__main__":
    df_out = run_benchmark_suite()
    print(df_out.to_string(index=False))
    ext_out = run_extended_research_benchmark()
    print("\nEXTENDED BENCHMARK:\n", json.dumps(ext_out, indent=2))
