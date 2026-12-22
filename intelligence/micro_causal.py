"""Micro-CCQRE: Gate-instance and qubit-level controlled causal fault localization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cirq
import numpy as np

from config.experiment_config import NoiseConfig
from core.circuit_analyzer import _op_name
from core.circuit_parser import CircuitSpec, get_measured_qubits, sorted_qubits
from core.metrics import evaluate_distribution_metrics
from core.noise_engine import _gate_noise_ops
from core.quantum_simulator import QuantumSimulator
from intelligence.intervention_engine import _paired_statistics


@dataclass
class GateCausalAttribution:
    op_index: int
    moment_index: int
    gate_name: str
    qubits: List[int]
    baseline_tv: float
    ablated_tv: float
    ate_tv: float  # negative means ablating this gate's noise improves output
    attribution_fraction: float
    p_value: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_index": self.op_index,
            "moment_index": self.moment_index,
            "gate_name": self.gate_name,
            "qubits": self.qubits,
            "baseline_tv": self.baseline_tv,
            "ablated_tv": self.ablated_tv,
            "ate_tv": self.ate_tv,
            "attribution_fraction": self.attribution_fraction,
            "p_value": self.p_value,
        }


def _inject_noise_skipping_op(
    circuit: cirq.Circuit,
    config: NoiseConfig,
    skip_op_index: Optional[int] = None,
    skip_qubit_index: Optional[int] = None,
) -> cirq.Circuit:
    """Inject NoiseConfig across all operations EXCEPT the intervened gate or qubit."""
    qubits = sorted_qubits(circuit)
    q_to_idx = {q: i for i, q in enumerate(qubits)}

    has_3q = any(len(op.qubits) > 2 and not cirq.is_measurement(op) for op in circuit.all_operations())
    base = (
        cirq.Circuit(cirq.decompose(circuit.all_operations(), keep=lambda op: len(op.qubits) <= 2 or cirq.is_measurement(op)))
        if has_3q
        else circuit
    )

    noisy_moments: List[cirq.Moment] = []
    op_counter = 0

    for moment in base.moments:
        gate_ops: List[cirq.Operation] = []
        noise_ops: List[cirq.Operation] = []
        ro_ops: List[cirq.Operation] = []
        meas_ops: List[cirq.Operation] = []

        for op in moment.operations:
            if cirq.is_measurement(op):
                if config.measurement_error_prob > 0.0:
                    for q in op.qubits:
                        if skip_qubit_index is not None and q_to_idx.get(q) == skip_qubit_index:
                            continue
                        ro_ops.append(cirq.bit_flip(config.measurement_error_prob).on(q))
                meas_ops.append(op)
            else:
                gate_ops.append(op)
                skip_this = (skip_op_index is not None and op_counter == skip_op_index)
                if not skip_this:
                    for nop in _gate_noise_ops(config, op.qubits):
                        if skip_qubit_index is not None and all(q_to_idx.get(nq) == skip_qubit_index for nq in nop.qubits):
                            continue
                        noise_ops.append(nop)
                op_counter += 1

        if gate_ops:
            noisy_moments.append(cirq.Moment(gate_ops))
        if noise_ops:
            noisy_moments.extend(cirq.Circuit(noise_ops).moments)
        if ro_ops:
            noisy_moments.extend(cirq.Circuit(ro_ops).moments)
        if meas_ops:
            noisy_moments.append(cirq.Moment(meas_ops))

    return cirq.Circuit(noisy_moments)


def localize_gate_faults(
    spec: CircuitSpec,
    noise_config: NoiseConfig,
    shots: int = 1024,
    base_seed: int = 42,
    num_seeds: int = 3,
    max_ops_to_profile: int = 24,
) -> tuple[List[GateCausalAttribution], Dict[int, float]]:
    """Run controlled per-gate do(noise(op_k) = 0) ablations to pinpoint causal fault hotspots."""
    sim = QuantumSimulator()
    sim_qc, key = sim._ensure_measurements(spec.circuit)
    has_3q = any(len(op.qubits) > 2 and not cirq.is_measurement(op) for op in sim_qc.all_operations())
    work_qc = (
        cirq.Circuit(cirq.decompose(sim_qc.all_operations(), keep=lambda op: len(op.qubits) <= 2 or cirq.is_measurement(op)))
        if has_3q
        else sim_qc
    )

    qubits = sorted_qubits(work_qc)
    q_to_idx = {q: i for i, q in enumerate(qubits)}
    m_qubits = get_measured_qubits(work_qc)
    seeds = [base_seed + i * 11 for i in range(max(2, num_seeds))]

    # Baseline noisy runs
    baseline_qc = _inject_noise_skipping_op(work_qc, noise_config)
    ideal_counts_by_seed = {}
    base_tv_by_seed = {}
    for s in seeds:
        ideal_counts_by_seed[s] = sim.run_ideal(work_qc, shots=shots, seed=s).counts
        dm_sim = cirq.DensityMatrixSimulator(seed=s)
        res = dm_sim.run(baseline_qc, repetitions=shots)
        cnts = sim._result_to_counts(res, key=key, width=len(m_qubits))
        bm = evaluate_distribution_metrics(
            ideal_counts_by_seed[s], cnts, spec.expected_outcomes or None, spec.get_success_predicate()
        )
        base_tv_by_seed[s] = bm.tv_distance

    # Enumerate unitary operations
    unitary_ops: List[tuple[int, int, cirq.Operation]] = []
    op_idx = 0
    for m_idx, moment in enumerate(work_qc.moments):
        for op in moment.operations:
            if not cirq.is_measurement(op):
                unitary_ops.append((op_idx, m_idx, op))
                op_idx += 1

    # Prioritize 2Q gates first if circuit exceeds max_ops_to_profile
    if len(unitary_ops) > max_ops_to_profile:
        unitary_ops = sorted(unitary_ops, key=lambda t: (-len(t[2].qubits), t[0]))[:max_ops_to_profile]
        unitary_ops.sort(key=lambda t: t[0])

    attributions: List[GateCausalAttribution] = []
    qubit_scores: Dict[int, float] = {i: 0.0 for i in range(len(qubits))}

    for o_idx, m_idx, op in unitary_ops:
        iv_qc = _inject_noise_skipping_op(work_qc, noise_config, skip_op_index=o_idx)
        b_list = [base_tv_by_seed[s] for s in seeds]
        iv_list = []
        for s in seeds:
            dm_sim = cirq.DensityMatrixSimulator(seed=s)
            res = dm_sim.run(iv_qc, repetitions=shots)
            cnts = sim._result_to_counts(res, key=key, width=len(m_qubits))
            mm = evaluate_distribution_metrics(
                ideal_counts_by_seed[s], cnts, spec.expected_outcomes or None, spec.get_success_predicate()
            )
            iv_list.append(mm.tv_distance)

        ate, _, _, _, p_val = _paired_statistics(b_list, iv_list)
        b_mean = float(np.mean(b_list))
        iv_mean = float(np.mean(iv_list))
        attr = float(max(0.0, (b_mean - iv_mean) / b_mean)) if b_mean > 1e-9 else 0.0
        q_idxs = [q_to_idx[q] for q in op.qubits]
        for qi in q_idxs:
            qubit_scores[qi] = qubit_scores.get(qi, 0.0) + max(0.0, -ate)

        attributions.append(
            GateCausalAttribution(
                op_index=o_idx,
                moment_index=m_idx,
                gate_name=_op_name(op).upper(),
                qubits=q_idxs,
                baseline_tv=b_mean,
                ablated_tv=iv_mean,
                ate_tv=ate,
                attribution_fraction=attr,
                p_value=p_val,
            )
        )

    attributions.sort(key=lambda a: a.ate_tv)
    return attributions, qubit_scores


def localize_moment_faults(
    spec: CircuitSpec,
    noise_config: NoiseConfig,
    shots: int = 512,
    base_seed: int = 42,
    num_seeds: int = 3,
    max_moments: int = 15,
) -> List[Dict[str, Any]]:
    """Fast moment/layer-level causal fault localization for deep circuits (>20 gates)."""
    sim = QuantumSimulator()
    sim_qc, key = sim._ensure_measurements(spec.circuit)
    has_3q = any(len(op.qubits) > 2 and not cirq.is_measurement(op) for op in sim_qc.all_operations())
    work_qc = (
        cirq.Circuit(cirq.decompose(sim_qc.all_operations(), keep=lambda op: len(op.qubits) <= 2 or cirq.is_measurement(op)))
        if has_3q
        else sim_qc
    )
    m_qubits = get_measured_qubits(work_qc)
    seeds = [base_seed + i * 11 for i in range(max(2, num_seeds))]

    # Map each moment to its op indices
    moment_op_indices: List[tuple[int, List[int], str]] = []
    op_counter = 0
    for m_idx, moment in enumerate(work_qc.moments):
        idxs = []
        names = []
        for op in moment.operations:
            if not cirq.is_measurement(op):
                idxs.append(op_counter)
                names.append(_op_name(op).upper())
                op_counter += 1
        if idxs:
            moment_op_indices.append((m_idx, idxs, ", ".join(names[:4])))

    if len(moment_op_indices) > max_moments:
        step = max(1, len(moment_op_indices) // max_moments)
        moment_op_indices = moment_op_indices[::step][:max_moments]

    base_qc = _inject_noise_skipping_op(work_qc, noise_config)
    ideal_by_seed = {s: sim.run_ideal(work_qc, shots=shots, seed=s).counts for s in seeds}
    base_tv = []
    for s in seeds:
        res = cirq.DensityMatrixSimulator(seed=s).run(base_qc, repetitions=shots)
        cnts = sim._result_to_counts(res, key=key, width=len(m_qubits))
        base_tv.append(
            evaluate_distribution_metrics(
                ideal_by_seed[s], cnts, spec.expected_outcomes or None, spec.get_success_predicate()
            ).tv_distance
        )

    layer_results: List[Dict[str, Any]] = []
    for m_idx, idxs, desc in moment_op_indices:
        skip_set = set(idxs)
        # Build intervened circuit skipping all ops in this moment
        noisy_moments: List[cirq.Moment] = []
        cur_op = 0
        for moment in work_qc.moments:
            g_ops, n_ops, ro_ops, m_ops = [], [], [], []
            for op in moment.operations:
                if cirq.is_measurement(op):
                    if noise_config.measurement_error_prob > 0:
                        for q in op.qubits:
                            ro_ops.append(cirq.bit_flip(noise_config.measurement_error_prob).on(q))
                    m_ops.append(op)
                else:
                    g_ops.append(op)
                    if cur_op not in skip_set:
                        n_ops.extend(_gate_noise_ops(noise_config, op.qubits))
                    cur_op += 1
            if g_ops:
                noisy_moments.append(cirq.Moment(g_ops))
            if n_ops:
                noisy_moments.extend(cirq.Circuit(n_ops).moments)
            if ro_ops:
                noisy_moments.extend(cirq.Circuit(ro_ops).moments)
            if m_ops:
                noisy_moments.append(cirq.Moment(m_ops))
        iv_qc = cirq.Circuit(noisy_moments)

        iv_tv = []
        for s in seeds:
            res = cirq.DensityMatrixSimulator(seed=s).run(iv_qc, repetitions=shots)
            cnts = sim._result_to_counts(res, key=key, width=len(m_qubits))
            iv_tv.append(
                evaluate_distribution_metrics(
                    ideal_by_seed[s], cnts, spec.expected_outcomes or None, spec.get_success_predicate()
                ).tv_distance
            )
        ate, _, _, _, p_val = _paired_statistics(base_tv, iv_tv)
        b_mean = float(np.mean(base_tv))
        attr = float(max(0.0, (b_mean - float(np.mean(iv_tv))) / b_mean)) if b_mean > 1e-9 else 0.0
        layer_results.append(
            {
                "moment_index": m_idx,
                "gates_in_moment": desc,
                "op_count": len(idxs),
                "ate_tv": ate,
                "attribution_fraction": attr,
                "p_value": p_val,
            }
        )

    layer_results.sort(key=lambda r: r["ate_tv"])
    return layer_results
