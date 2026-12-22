"""Heterogeneous QPU Topology Digital Twin, SWAP Routing, and Calibration Noise Injection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cirq
import networkx as nx
import numpy as np

from core.circuit_parser import get_measured_qubits, sorted_qubits


@dataclass
class QPUCalibrationProfile:
    name: str
    description: str
    num_qubits: int
    edges: List[Tuple[int, int]]
    t1_us: Dict[int, float]
    t2_us: Dict[int, float]
    error_1q: Dict[int, float]
    error_2q: Dict[Tuple[int, int], float]
    readout_error: Dict[int, float]
    coherent_overrotation_rad: float = 0.0
    gate_time_1q_ns: float = 35.0
    gate_time_2q_ns: float = 300.0

    def coupling_graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.num_qubits))
        for u, v in self.edges:
            g.add_edge(u, v, error_2q=self.error_2q.get((u, v), self.error_2q.get((v, u), 0.015)))
        return g


def get_qpu_profile(profile_name: str) -> QPUCalibrationProfile:
    """Return realistic offline superconducting QPU calibration profiles."""
    if profile_name == "ibm_5q_heavy_hex_slice":
        edges = [(0, 1), (1, 2), (1, 3), (3, 4)]
        return QPUCalibrationProfile(
            name="ibm_5q_heavy_hex_slice",
            description="5-Qubit T-Junction Heavy-Hex Slice (heterogeneous T1/T2, noisy q3-q4 coupler)",
            num_qubits=5,
            edges=edges,
            t1_us={0: 145.0, 1: 180.0, 2: 120.0, 3: 95.0, 4: 80.0},
            t2_us={0: 110.0, 1: 150.0, 2: 90.0, 3: 65.0, 4: 55.0},
            error_1q={0: 0.0008, 1: 0.0005, 2: 0.0012, 3: 0.0018, 4: 0.0025},
            error_2q={(0, 1): 0.009, (1, 2): 0.012, (1, 3): 0.018, (3, 4): 0.042},
            readout_error={0: 0.015, 1: 0.012, 2: 0.022, 3: 0.030, 4: 0.045},
            coherent_overrotation_rad=0.04,
        )
    if profile_name == "ibm_7q_heavy_hex":
        edges = [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5), (5, 6)]
        return QPUCalibrationProfile(
            name="ibm_7q_heavy_hex",
            description="7-Qubit Heavy-Hex Cell with Asymmetric Coupler Noise",
            num_qubits=7,
            edges=edges,
            t1_us={0: 160.0, 1: 175.0, 2: 130.0, 3: 115.0, 4: 90.0, 5: 140.0, 6: 85.0},
            t2_us={0: 125.0, 1: 140.0, 2: 95.0, 3: 80.0, 4: 60.0, 5: 110.0, 6: 58.0},
            error_1q={i: 0.0008 + 0.0003 * i for i in range(7)},
            error_2q={(0, 1): 0.008, (1, 2): 0.011, (1, 3): 0.015, (3, 4): 0.035, (4, 5): 0.024, (5, 6): 0.038},
            readout_error={0: 0.012, 1: 0.010, 2: 0.018, 3: 0.025, 4: 0.035, 5: 0.020, 6: 0.040},
            coherent_overrotation_rad=0.035,
        )
    edges = [
        (0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),
        (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8),
    ]
    return QPUCalibrationProfile(
        name="grid_9q_processor",
        description="3x3 2D Planar Grid Processor (9 Qubits)",
        num_qubits=9,
        edges=edges,
        t1_us={i: 120.0 - 5.0 * (i % 4) for i in range(9)},
        t2_us={i: 95.0 - 5.0 * (i % 4) for i in range(9)},
        error_1q={i: 0.001 + 0.0002 * i for i in range(9)},
        error_2q={e: 0.012 + 0.003 * (idx % 4) for idx, e in enumerate(edges)},
        readout_error={i: 0.015 + 0.003 * (i % 3) for i in range(9)},
        coherent_overrotation_rad=0.03,
    )


def list_qpu_profiles() -> List[str]:
    return ["ibm_5q_heavy_hex_slice", "ibm_7q_heavy_hex", "grid_9q_processor"]


def route_circuit_to_topology(
    circuit: cirq.Circuit,
    profile: QPUCalibrationProfile,
    initial_mapping: Optional[Dict[int, int]] = None,
) -> Tuple[cirq.Circuit, Dict[str, int]]:
    """Route a logical Cirq circuit onto `profile.coupling_graph()` via shortest-path SWAP insertion."""
    logical_qs = sorted_qubits(circuit)
    n_log = len(logical_qs)
    if n_log > profile.num_qubits:
        raise ValueError(
            f"Circuit requires {n_log} qubits but profile '{profile.name}' has {profile.num_qubits}."
        )

    phys_qs = cirq.LineQubit.range(profile.num_qubits)
    g = profile.coupling_graph()
    log_to_idx = {q: i for i, q in enumerate(logical_qs)}

    if initial_mapping is None:
        node_scores = []
        for node in g.nodes():
            inc = [d["error_2q"] for _, _, d in g.edges(node, data=True)]
            avg_2q = float(np.mean(inc)) if inc else 0.05
            score = avg_2q + profile.readout_error.get(node, 0.02)
            node_scores.append((score, node))
        node_scores.sort()
        start = node_scores[0][1]
        ordered_phys = list(nx.bfs_tree(g, start).nodes())
        mapping = {i: ordered_phys[i] for i in range(n_log)}
    else:
        mapping = dict(initial_mapping)

    phys_to_log: Dict[int, Optional[int]] = {p: None for p in range(profile.num_qubits)}
    for l_i, p_i in mapping.items():
        phys_to_log[p_i] = l_i

    routed_ops: List[cirq.Operation] = []
    swaps_inserted = 0

    for op in circuit.all_operations():
        if cirq.is_measurement(op):
            continue
        q_idxs = [log_to_idx[q] for q in op.qubits]
        if len(q_idxs) == 1:
            p = mapping[q_idxs[0]]
            routed_ops.append(op.gate.on(phys_qs[p]))
        elif len(q_idxs) == 2:
            l0, l1 = q_idxs[0], q_idxs[1]
            p0, p1 = mapping[l0], mapping[l1]
            if not g.has_edge(p0, p1):
                path = nx.shortest_path(g, p0, p1, weight="error_2q")
                for step_a, step_b in zip(path[:-2], path[1:-1]):
                    routed_ops.append(cirq.SWAP(phys_qs[step_a], phys_qs[step_b]))
                    swaps_inserted += 1
                    la, lb = phys_to_log[step_a], phys_to_log[step_b]
                    phys_to_log[step_a], phys_to_log[step_b] = lb, la
                    if la is not None:
                        mapping[la] = step_b
                    if lb is not None:
                        mapping[lb] = step_a
                p0, p1 = mapping[l0], mapping[l1]
            routed_ops.append(op.gate.on(phys_qs[p0], phys_qs[p1]))
        else:
            raise ValueError("Decompose 3+ qubit gates before topology routing.")

    measured_log = [log_to_idx[q] for q in get_measured_qubits(circuit)]
    meas_phys = [phys_qs[mapping[l_i]] for l_i in measured_log]
    routed_circuit = cirq.Circuit(routed_ops)
    routed_circuit.append(cirq.measure(*meas_phys, key="m"))

    stats = {
        "swaps_inserted": swaps_inserted,
        "routed_depth": max(0, len(routed_circuit) - 1),
        "routed_gate_count": len(routed_ops),
    }
    return routed_circuit, stats


def inject_hardware_noise(
    circuit: cirq.Circuit,
    profile: QPUCalibrationProfile,
    include_coherent_drift: bool = True,
) -> cirq.Circuit:
    """Inject heterogeneous per-qubit T1/T2 thermal damping, per-edge 2Q error, coherent drift & readout."""
    noisy_moments: List[cirq.Moment] = []
    q_to_idx = {q: i for i, q in enumerate(sorted_qubits(circuit))}

    for moment in circuit.moments:
        gate_ops: List[cirq.Operation] = []
        drift_ops: List[cirq.Operation] = []
        noise_ops: List[cirq.Operation] = []
        ro_ops: List[cirq.Operation] = []
        meas_ops: List[cirq.Operation] = []

        for op in moment.operations:
            if cirq.is_measurement(op):
                for q in op.qubits:
                    qi = q.x if isinstance(q, cirq.LineQubit) else q_to_idx[q]
                    p_ro = profile.readout_error.get(qi, 0.02)
                    if p_ro > 0:
                        ro_ops.append(cirq.bit_flip(p_ro).on(q))
                meas_ops.append(op)
                continue

            gate_ops.append(op)
            if len(op.qubits) == 1:
                q0 = op.qubits[0]
                qi = q0.x if isinstance(q0, cirq.LineQubit) else q_to_idx[q0]
                p1 = profile.error_1q.get(qi, 0.001)
                if p1 > 0:
                    noise_ops.append(cirq.depolarize(p1, n_qubits=1).on(q0))
                if include_coherent_drift and profile.coherent_overrotation_rad > 0:
                    drift_ops.append(cirq.rx(profile.coherent_overrotation_rad * 0.25).on(q0))
            elif len(op.qubits) == 2:
                q0, q1 = op.qubits
                i0 = q0.x if isinstance(q0, cirq.LineQubit) else q_to_idx[q0]
                i1 = q1.x if isinstance(q1, cirq.LineQubit) else q_to_idx[q1]
                p2 = profile.error_2q.get((i0, i1), profile.error_2q.get((i1, i0), 0.02))
                if p2 > 0:
                    noise_ops.append(cirq.depolarize(p2, n_qubits=2).on(q0, q1))
                if include_coherent_drift and profile.coherent_overrotation_rad > 0:
                    drift_ops.append(cirq.ZZPowGate(exponent=profile.coherent_overrotation_rad / math.pi).on(q0, q1))

        has_2q = any(len(op.qubits) >= 2 for op in gate_ops)
        dur_us = (profile.gate_time_2q_ns if has_2q else profile.gate_time_1q_ns) / 1000.0
        if gate_ops:
            noisy_moments.append(cirq.Moment(gate_ops))
            if drift_ops:
                noisy_moments.extend(cirq.Circuit(drift_ops).moments)
            if noise_ops:
                noisy_moments.extend(cirq.Circuit(noise_ops).moments)
            idle_ops: List[cirq.Operation] = []
            for q in sorted_qubits(circuit):
                qi = q.x if isinstance(q, cirq.LineQubit) else q_to_idx[q]
                t1 = max(1.0, profile.t1_us.get(qi, 100.0))
                t2 = max(1.0, profile.t2_us.get(qi, 80.0))
                gamma_amp = min(0.25, 1.0 - math.exp(-dur_us / t1))
                inv_tphi = max(0.0, (1.0 / t2) - (1.0 / (2.0 * t1)))
                gamma_phase = min(0.25, 1.0 - math.exp(-dur_us * inv_tphi)) if inv_tphi > 0 else 0.0
                if gamma_amp > 1e-6:
                    idle_ops.append(cirq.amplitude_damp(gamma_amp).on(q))
                if gamma_phase > 1e-6:
                    idle_ops.append(cirq.phase_damp(gamma_phase).on(q))
            if idle_ops:
                noisy_moments.extend(cirq.Circuit(idle_ops).moments)
        if ro_ops:
            noisy_moments.extend(cirq.Circuit(ro_ops).moments)
        if meas_ops:
            noisy_moments.append(cirq.Moment(meas_ops))

    return cirq.Circuit(noisy_moments)
