"""Structural Cirq circuit analysis: depth, gate dependencies, entanglement, and optimization hints."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import cirq
import networkx as nx
import numpy as np

from core.circuit_parser import sorted_qubits, strip_measurements


@dataclass
class CircuitAnalysis:
    num_qubits: int
    num_clbits: int
    circuit_depth: int
    gate_count: int
    total_operations: int
    single_qubit_gate_count: int
    two_qubit_gate_count: int
    multi_qubit_gate_count: int
    measurement_count: int
    gate_type_counts: Dict[str, int]
    execution_order: List[Dict[str, Any]]
    gate_dependencies: List[Tuple[int, int]]
    entangling_ratio: float
    interaction_edges: List[Tuple[int, int, int]]
    connected_qubit_components: int
    max_qubit_degree: int
    optimization_opportunities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_qubits": self.num_qubits,
            "num_clbits": self.num_clbits,
            "circuit_depth": self.circuit_depth,
            "gate_count": self.gate_count,
            "total_operations": self.total_operations,
            "single_qubit_gate_count": self.single_qubit_gate_count,
            "two_qubit_gate_count": self.two_qubit_gate_count,
            "multi_qubit_gate_count": self.multi_qubit_gate_count,
            "measurement_count": self.measurement_count,
            "gate_type_counts": self.gate_type_counts,
            "execution_order": self.execution_order,
            "gate_dependencies": self.gate_dependencies,
            "entangling_ratio": self.entangling_ratio,
            "interaction_edges": self.interaction_edges,
            "connected_qubit_components": self.connected_qubit_components,
            "max_qubit_degree": self.max_qubit_degree,
            "optimization_opportunities": self.optimization_opportunities,
        }


def _op_name(op: cirq.Operation) -> str:
    if cirq.is_measurement(op):
        return "measure"
    gate = op.gate
    if gate is None:
        return "op"
    if gate == cirq.H:
        return "h"
    if gate == cirq.X:
        return "x"
    if gate == cirq.Y:
        return "y"
    if gate == cirq.Z:
        return "z"
    if gate == cirq.S:
        return "s"
    if gate == cirq.T:
        return "t"
    if gate == cirq.CNOT:
        return "cx"
    if gate == cirq.CZ:
        return "cz"
    if gate == cirq.SWAP:
        return "swap"
    if gate == cirq.CCX:
        return "ccx"
    if gate == cirq.CCZ:
        return "ccz"
    return str(gate).split("(")[0].lower()


def analyze_circuit(circuit: cirq.Circuit) -> CircuitAnalysis:
    """Extract structural, dependency, entanglement, and optimization metadata from a Cirq circuit."""
    qubits = sorted_qubits(circuit)
    q_to_idx = {q: i for i, q in enumerate(qubits)}

    gate_type_counts: Dict[str, int] = {}
    execution_order: List[Dict[str, Any]] = []
    single_q = 0
    two_q = 0
    multi_q = 0
    meas_count = 0

    interaction_graph = nx.Graph()
    interaction_graph.add_nodes_from(range(len(qubits)))
    edge_weights: Dict[Tuple[int, int], int] = {}

    last_op_on_qubit: Dict[int, int] = {}
    dependencies: List[Tuple[int, int]] = []

    op_idx = 0
    for op in circuit.all_operations():
        name = _op_name(op)
        q_indices = [q_to_idx[q] for q in op.qubits]
        gate_type_counts[name] = gate_type_counts.get(name, 0) + 1

        if cirq.is_measurement(op):
            meas_count += len(q_indices)
        else:
            if len(q_indices) == 1:
                single_q += 1
            elif len(q_indices) == 2:
                two_q += 1
            else:
                multi_q += 1

            if len(q_indices) >= 2:
                for i in range(len(q_indices)):
                    for j in range(i + 1, len(q_indices)):
                        u, v = sorted((q_indices[i], q_indices[j]))
                        edge_weights[(u, v)] = edge_weights.get((u, v), 0) + 1
                        interaction_graph.add_edge(u, v)

        execution_order.append(
            {
                "index": op_idx,
                "gate": name,
                "qubits": q_indices,
                "str": str(op),
            }
        )
        for qi in q_indices:
            if qi in last_op_on_qubit:
                dependencies.append((last_op_on_qubit[qi], op_idx))
            last_op_on_qubit[qi] = op_idx
        op_idx += 1

    gate_count = single_q + two_q + multi_q
    total_operations = gate_count + meas_count
    entangling_ratio = float((two_q + multi_q) / gate_count) if gate_count > 0 else 0.0
    interaction_edges = [(u, v, w) for (u, v), w in sorted(edge_weights.items())]
    connected_components = nx.number_connected_components(interaction_graph)
    degrees = [deg for _, deg in interaction_graph.degree()]
    max_degree = max(degrees) if degrees else 0

    no_meas = strip_measurements(circuit)
    unitary_depth = len(no_meas)

    opportunities = _detect_optimization_opportunities(circuit, q_to_idx)

    return CircuitAnalysis(
        num_qubits=len(qubits),
        num_clbits=meas_count,
        circuit_depth=unitary_depth,
        gate_count=gate_count,
        total_operations=total_operations,
        single_qubit_gate_count=single_q,
        two_qubit_gate_count=two_q,
        multi_qubit_gate_count=multi_q,
        measurement_count=meas_count,
        gate_type_counts=gate_type_counts,
        execution_order=execution_order,
        gate_dependencies=dependencies,
        entangling_ratio=entangling_ratio,
        interaction_edges=interaction_edges,
        connected_qubit_components=connected_components,
        max_qubit_degree=max_degree,
        optimization_opportunities=opportunities,
    )


def _detect_optimization_opportunities(
    circuit: cirq.Circuit, q_to_idx: Dict[cirq.Qid, int]
) -> List[str]:
    """Identify adjacent inverse pairs, identity gates, and mergeable single-qubit runs."""
    opportunities: List[str] = []
    wire_ops: Dict[cirq.Qid, List[cirq.Operation]] = {q: [] for q in q_to_idx}
    for op in circuit.all_operations():
        if cirq.is_measurement(op):
            continue
        for q in op.qubits:
            wire_ops[q].append(op)

    for q, ops in wire_ops.items():
        qi = q_to_idx[q]
        for a, b in zip(ops, ops[1:]):
            if a.qubits == b.qubits and len(a.qubits) == 1:
                try:
                    u = cirq.unitary(a) @ cirq.unitary(b)
                    # Check if a*b == global_phase * I
                    diag = np.diag(u)
                    if np.allclose(np.abs(diag), 1.0, atol=1e-7) and np.allclose(
                        u, diag[0] * np.eye(2), atol=1e-7
                    ):
                        opportunities.append(
                            f"Adjacent inverse 1Q pair ({_op_name(a)} -> {_op_name(b)}) on q{qi} cancels to identity."
                        )
                    else:
                        opportunities.append(
                            f"Consecutive 1Q gates ({_op_name(a)}, {_op_name(b)}) on q{qi} can be fused."
                        )
                except (TypeError, ValueError):
                    pass
            elif a == b and len(a.qubits) == 2:
                try:
                    u2 = cirq.unitary(a) @ cirq.unitary(b)
                    if np.allclose(u2, np.eye(4), atol=1e-7):
                        qids = [q_to_idx[qq] for qq in a.qubits]
                        opportunities.append(
                            f"Adjacent self-inverse 2Q pair ({_op_name(a)}) on qubits {qids} cancels to identity."
                        )
                except (TypeError, ValueError):
                    pass

    return list(dict.fromkeys(opportunities))
