"""Causal dependency graph (NetworkX) distinguishing observational correlation from interventional evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from scipy import stats


@dataclass
class CausalEdgeEvidence:
    source: str
    target: str
    edge_status: str  # "structural_hypothesized" | "correlational_observed" | "interventional_verified"
    mechanism: str
    estimated_effect: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    p_value: Optional[float] = None
    correlation_r: Optional[float] = None
    supporting_experiment_ids: List[str] = field(default_factory=list)


class CausalDependencyGraph:
    """Directed Acyclic Graph (DAG) linking circuit features, noise factors, and output degradation.

    Important methodological guarantee:
    A structural DAG encodes domain hypotheses about causal ordering; it is NOT treated as
    proven causal truth until edges are updated with controlled `do(...)` intervention results.
    """

    NODE_CATEGORIES: Dict[str, str] = {
        "circuit_depth": "circuit",
        "gate_count": "circuit",
        "two_qubit_gate_count": "circuit",
        "entangling_ratio": "circuit",
        "noise_type": "noise",
        "noise_intensity": "noise",
        "depolarizing_prob": "noise",
        "bit_flip_prob": "noise",
        "phase_flip_prob": "noise",
        "amplitude_damping": "noise",
        "phase_damping": "noise",
        "measurement_error_prob": "noise",
        "gate_error_accumulation": "mechanism",
        "decoherence_exposure": "mechanism",
        "readout_corruption": "mechanism",
        "tv_distance": "outcome",
        "hellinger_distance": "outcome",
        "success_probability": "outcome",
    }

    BASE_EDGES: List[Tuple[str, str, str]] = [
        ("circuit_depth", "decoherence_exposure", "Deeper schedules prolong qubit idling & damping exposure."),
        ("gate_count", "gate_error_accumulation", "More gates incur more noisy physical operations."),
        ("two_qubit_gate_count", "gate_error_accumulation", "2Q entangling gates carry higher error rates."),
        ("entangling_ratio", "gate_error_accumulation", "Higher entangling density amplifies correlated errors."),
        ("noise_type", "gate_error_accumulation", "Channel structure determines Pauli vs coherent/damping faults."),
        ("noise_intensity", "gate_error_accumulation", "Higher channel probability raises per-gate fault rate."),
        ("depolarizing_prob", "gate_error_accumulation", "Depolarizing noise mixes state toward maximally mixed."),
        ("bit_flip_prob", "gate_error_accumulation", "Pauli-X channel flips computational populations."),
        ("phase_flip_prob", "decoherence_exposure", "Pauli-Z channel degrades phase coherence & interference."),
        ("amplitude_damping", "decoherence_exposure", "T1 energy relaxation biases state toward |0>."),
        ("phase_damping", "decoherence_exposure", "T2 pure dephasing suppresses off-diagonal coherences."),
        ("measurement_error_prob", "readout_corruption", "Symmetric readout bit-flip misclassifies measured outcomes."),
        ("gate_error_accumulation", "tv_distance", "Accumulated gate errors shift output distribution from ideal."),
        ("gate_error_accumulation", "success_probability", "Gate faults scatter probability mass out of target states."),
        ("decoherence_exposure", "tv_distance", "Decoherence alters interference and outcome frequencies."),
        ("decoherence_exposure", "success_probability", "Phase/amplitude decay reduces algorithmic success probability."),
        ("readout_corruption", "tv_distance", "Readout bit-flips distort observed histogram vs ideal."),
        ("readout_corruption", "success_probability", "Readout errors reduce observed probability of valid answers."),
        ("tv_distance", "hellinger_distance", "Both quantify classical divergence between ideal and noisy distributions."),
    ]

    def __init__(self) -> None:
        self.graph = nx.DiGraph()
        for node, cat in self.NODE_CATEGORIES.items():
            self.graph.add_node(node, category=cat)
        for src, dst, mech in self.BASE_EDGES:
            self.graph.add_edge(
                src,
                dst,
                edge_status="structural_hypothesized",
                mechanism=mech,
                estimated_effect=None,
                ci_low=None,
                ci_high=None,
                p_value=None,
                correlation_r=None,
                supporting_experiment_ids=[],
            )
        assert nx.is_directed_acyclic_graph(self.graph), "Causal dependency graph must remain a DAG."

    def update_from_observational_history(self, experiments: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Attach observational Pearson/Spearman correlations WITHOUT claiming causal proof."""
        if len(experiments) < 3:
            return {}
        feature_map = {
            "circuit_depth": [float(e.get("circuit_depth", 0)) for e in experiments],
            "gate_count": [float(e.get("gate_count", 0)) for e in experiments],
            "two_qubit_gate_count": [float(e.get("two_qubit_gate_count", 0)) for e in experiments],
            "noise_intensity": [float(e.get("noise_intensity", 0.0)) for e in experiments],
        }
        tv_vals = np.array([float(e.get("tv_distance", 0.0)) for e in experiments], dtype=float)
        succ_vals = np.array([float(e.get("success_probability_noisy", 0.0)) for e in experiments], dtype=float)

        summary: Dict[str, Dict[str, Any]] = {}
        for feat, vals in feature_map.items():
            arr = np.array(vals, dtype=float)
            if np.std(arr) < 1e-12 or np.std(tv_vals) < 1e-12:
                continue
            r_tv, p_tv = stats.pearsonr(arr, tv_vals)
            r_succ = 0.0
            if np.std(succ_vals) >= 1e-12:
                r_succ, _ = stats.pearsonr(arr, succ_vals)
            summary[feat] = {
                "pearson_r_tv": float(r_tv),
                "observational_p_tv": float(p_tv),
                "pearson_r_success": float(r_succ),
                "evidence_type": "CORRELATION_ONLY (not causal proof)",
            }
            # Annotate outgoing path toward tv_distance/mechanisms as correlational if still hypothesized
            for _, dst, data in self.graph.out_edges(feat, data=True):
                data["correlation_r"] = float(r_tv)
                if data["edge_status"] == "structural_hypothesized":
                    data["edge_status"] = "correlational_observed"
        return summary

    def compute_partial_correlations(self, experiments: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Compute confounding-adjusted OLS partial correlations on observational history (still non-causal)."""
        if len(experiments) < 6:
            return {}
        cols = ["circuit_depth", "gate_count", "two_qubit_gate_count", "noise_intensity"]
        X = np.array([[float(e.get(c, 0.0)) for c in cols] for e in experiments], dtype=float)
        y = np.array([float(e.get("tv_distance", 0.0)) for e in experiments], dtype=float)
        if np.std(y) < 1e-12:
            return {}

        from sklearn.linear_model import LinearRegression

        out: Dict[str, Dict[str, Any]] = {}
        for idx, col in enumerate(cols):
            xi = X[:, idx]
            if np.std(xi) < 1e-12:
                continue
            others = np.delete(X, idx, axis=1)
            # Residualize both xi and y on all other covariates
            res_x = xi - LinearRegression().fit(others, xi).predict(others)
            res_y = y - LinearRegression().fit(others, y).predict(others)
            if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
                continue
            r_part, p_part = stats.pearsonr(res_x, res_y)
            out[col] = {
                "partial_r_tv": float(r_part),
                "partial_p_value": float(p_part),
                "controlled_for": [c for c in cols if c != col],
                "evidence_type": "CONFOUNDING_ADJUSTED_OBSERVATIONAL (verify via do-intervention)",
            }
        return out

    def update_from_interventions(
        self, interventions: List[Dict[str, Any]], experiment_id: Optional[str] = None
    ) -> None:
        """Annotate causal edges using measured controlled `do(...)` intervention ATEs."""
        factor_to_node = {
            "bit_flip_prob": "bit_flip_prob",
            "phase_flip_prob": "phase_flip_prob",
            "depolarizing_prob": "depolarizing_prob",
            "single_qubit_depolarizing": "depolarizing_prob",
            "two_qubit_depolarizing": "depolarizing_prob",
            "amplitude_damping_gamma": "amplitude_damping",
            "phase_damping_gamma": "phase_damping",
            "measurement_error_prob": "measurement_error_prob",
            "noise_intensity": "noise_intensity",
            "circuit_depth": "circuit_depth",
            "gate_count": "gate_count",
            "readout_mitigation": "measurement_error_prob",
        }
        for iv in interventions:
            fname = str(iv.get("factor_name", ""))
            node = factor_to_node.get(fname)
            if node is None or node not in self.graph:
                continue
            effect = float(iv.get("estimated_effect", 0.0))
            ci_low = float(iv.get("ci_low", effect))
            ci_high = float(iv.get("ci_high", effect))
            p_val = float(iv.get("p_value", 1.0))

            # Update direct outgoing edges and downstream outcome edges connected to this node
            for u, v, data in self.graph.out_edges(node, data=True):
                data["edge_status"] = "interventional_verified"
                data["estimated_effect"] = effect
                data["ci_low"] = ci_low
                data["ci_high"] = ci_high
                data["p_value"] = p_val
                if experiment_id and experiment_id not in data["supporting_experiment_ids"]:
                    data["supporting_experiment_ids"].append(experiment_id)

            # Also record direct interventional shortcut edge from intervened node to outcome metric
            outcome = str(iv.get("outcome_metric", "tv_distance"))
            if outcome in self.graph and not self.graph.has_edge(node, outcome):
                self.graph.add_edge(
                    node,
                    outcome,
                    edge_status="interventional_verified",
                    mechanism=f"Controlled do({fname}) intervention measured effect on {outcome}.",
                    estimated_effect=effect,
                    ci_low=ci_low,
                    ci_high=ci_high,
                    p_value=p_val,
                    correlation_r=None,
                    supporting_experiment_ids=[experiment_id] if experiment_id else [],
                )
            elif outcome in self.graph and self.graph.has_edge(node, outcome):
                data = self.graph[node][outcome]
                data["edge_status"] = "interventional_verified"
                data["estimated_effect"] = effect
                data["ci_low"] = ci_low
                data["ci_high"] = ci_high
                data["p_value"] = p_val
                if experiment_id and experiment_id not in data["supporting_experiment_ids"]:
                    data["supporting_experiment_ids"].append(experiment_id)

    def inspect_variable(self, variable: str) -> Dict[str, Any]:
        """Return upstream suspected contributors, downstream effects, and verified evidence for a node."""
        if variable not in self.graph:
            raise ValueError(f"Unknown causal graph node '{variable}'.")
        ancestors = sorted(nx.ancestors(self.graph, variable))
        descendants = sorted(nx.descendants(self.graph, variable))
        incoming = [
            {
                "source": u,
                "target": v,
                **data,
            }
            for u, v, data in self.graph.in_edges(variable, data=True)
        ]
        outgoing = [
            {
                "source": u,
                "target": v,
                **data,
            }
            for u, v, data in self.graph.out_edges(variable, data=True)
        ]
        return {
            "variable": variable,
            "category": self.graph.nodes[variable].get("category", "unknown"),
            "upstream_contributors": ancestors,
            "downstream_impacts": descendants,
            "incoming_edges": incoming,
            "outgoing_edges": outgoing,
        }

    def to_serializable(self) -> Dict[str, Any]:
        return {
            "nodes": [
                {"id": n, "category": d.get("category", "unknown")}
                for n, d in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **d}
                for u, v, d in self.graph.edges(data=True)
            ],
        }
