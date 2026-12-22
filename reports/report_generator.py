"""ReportLab PDF scientific experiment report generator for Q-TRACE."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config.settings import get_settings
from core.backend_adapter import circuit_to_qasm3
from core.circuit_parser import parse_qasm2_safe
from core.metrics import normalize_counts
from visualization.circuit_visualizer import save_circuit_matplotlib
from visualization.noise_charts import save_distribution_matplotlib
from visualization.performance_charts import save_intervention_matplotlib


def _make_table(rows: List[List[str]], col_widths=None) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#0f172a")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


class ResearchReportGenerator:
    """Generates reproducible multi-section PDF research reports from experiment bundles."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def generate_pdf(
        self,
        bundle: Dict[str, Any],
        output_path: Optional[Path] = None,
    ) -> Path:
        exp = bundle["experiment"]
        interventions = bundle.get("interventions", [])
        repairs = bundle.get("repairs", [])
        decisions = bundle.get("agent_decisions", [])

        exp_id = exp["experiment_id"]
        if output_path is None:
            output_path = self.settings.reports_dir / f"QTRACE_Report_{exp_id}.pdf"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        styles = getSampleStyleSheet()
        h1 = ParagraphStyle(
            "QTraceH1",
            parent=styles["Heading1"],
            fontSize=16,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=8,
        )
        h2 = ParagraphStyle(
            "QTraceH2",
            parent=styles["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#0369a1"),
            spaceBefore=10,
            spaceAfter=4,
        )
        body = ParagraphStyle(
            "QTraceBody",
            parent=styles["BodyText"],
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#1e293b"),
        )

        story: List[Any] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Project Information
            story.append(Paragraph("Q-TRACE Scientific Experiment Report", h1))
            story.append(
                Paragraph(
                    f"<b>{self.settings.full_title}</b><br/>"
                    f"<i>{self.settings.tagline}</i><br/>"
                    f"Experiment ID: <b>{exp_id}</b> | Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
                    body,
                )
            )
            story.append(Spacer(1, 0.12 * inch))

            # 2. Experiment Objective
            story.append(Paragraph("2. Experiment Objective", h2))
            story.append(
                Paragraph(
                    f"Investigate noise-induced degradation on <b>{exp['circuit_name']}</b> "
                    f"({exp['algorithm']}), isolate causal error mechanisms via controlled "
                    f"do-calculus interventions, evaluate counterfactual alternatives, generate "
                    f"candidate repairs under strict equivalence constraints, and perform "
                    f"independent statistical and held-out generalization verification.",
                    body,
                )
            )

            # 3. Quantum Circuit Description
            story.append(Paragraph("3. Quantum Circuit Description", h2))
            story.append(
                _make_table(
                    [
                        ["Property", "Value"],
                        ["Circuit / Algorithm", f"{exp['circuit_name']} ({exp['algorithm']})"],
                        ["Qubits", str(exp["num_qubits"])],
                        ["Circuit Depth", str(exp["circuit_depth"])],
                        ["Gate Count (2Q Gates)", f"{exp['gate_count']} ({exp['two_qubit_gate_count']})"],
                        ["Shots / Random Seed", f"{exp['shots']} / {exp['seed']}"],
                    ],
                    col_widths=[2.2 * inch, 4.3 * inch],
                )
            )
            story.append(Spacer(1, 0.08 * inch))
            try:
                spec = parse_qasm2_safe(exp["circuit_qasm"], name=exp["circuit_name"])
                circ_png = save_circuit_matplotlib(
                    spec.circuit, tmp / "circuit.png", title=f"Input Circuit: {exp['circuit_name']}"
                )
                story.append(Image(str(circ_png), width=6.2 * inch, height=2.2 * inch))
            except Exception:
                story.append(Paragraph("Circuit diagram unavailable for current QASM payload.", body))

            # 4. Noise Configuration
            story.append(Paragraph("4. Noise Configuration", h2))
            nc = exp.get("noise_config", {})
            nc_rows = [["Channel Parameter", "Configured Value"]]
            for k, v in nc.items():
                if k != "label":
                    nc_rows.append([str(k), str(v)])
            story.append(_make_table(nc_rows, col_widths=[2.6 * inch, 3.9 * inch]))

            # 5. Baseline Results & 6. Failure Analysis
            story.append(Paragraph("5. Baseline Results & 6. Failure Analysis", h2))
            story.append(
                _make_table(
                    [
                        ["Metric", "Value", "Interpretation"],
                        ["Total Variation Distance", f"{exp['tv_distance']:.4f}", "L1/2 distance between ideal & noisy distributions"],
                        ["Hellinger Distance", f"{exp['hellinger_distance']:.4f}", "Metric distance in [0, 1] on probability amplitudes"],
                        ["Classical Fidelity", f"{exp['classical_fidelity']:.4f}", "Bhattacharyya squared overlap (upper-bounds state fidelity)"],
                        ["Success Probability (Ideal -> Noisy)", f"{exp['success_probability_ideal']:.4f} -> {exp['success_probability_noisy']:.4f}", f"Drop: {exp['success_probability_ideal'] - exp['success_probability_noisy']:+.4f}"],
                        ["Failure Severity Classification", str(exp["failure_severity"]), f"Simulation time: {exp['simulation_time_ms']:.1f} ms"],
                    ],
                    col_widths=[2.1 * inch, 1.4 * inch, 3.0 * inch],
                )
            )
            story.append(Spacer(1, 0.08 * inch))
            ideal_p = normalize_counts(exp.get("ideal_counts", {}))
            noisy_p = normalize_counts(exp.get("noisy_counts", {}))
            dist_png = save_distribution_matplotlib(
                ideal_p, noisy_p, tmp / "dist.png", title="Baseline Ideal vs Noisy Distribution"
            )
            story.append(Image(str(dist_png), width=6.2 * inch, height=2.7 * inch))

            # 7. Causal Investigation
            story.append(Paragraph("7. Causal Investigation (Controlled do-Interventions)", h2))
            if interventions:
                iv_rows = [["Factor", "Intervention", "ATE (TV)", "95% CI", "p-value"]]
                for iv in interventions:
                    iv_rows.append(
                        [
                            str(iv["factor_name"]),
                            f"{iv['baseline_value']} -> {iv['intervened_value']}",
                            f"{iv['estimated_effect']:+.4f}",
                            f"[{iv['ci_low']:+.4f}, {iv['ci_high']:+.4f}]",
                            f"{iv['p_value']:.4g}",
                        ]
                    )
                story.append(_make_table(iv_rows, col_widths=[1.4 * inch, 1.8 * inch, 0.9 * inch, 1.5 * inch, 0.9 * inch]))
                story.append(Spacer(1, 0.08 * inch))
                iv_png = save_intervention_matplotlib(interventions, tmp / "interventions.png")
                story.append(Image(str(iv_png), width=6.0 * inch, height=2.2 * inch))
            else:
                story.append(Paragraph("No controlled interventions logged for this run.", body))

            # 8. Counterfactual Experiments
            story.append(Paragraph("8. Counterfactual Experiments", h2))
            cf_payloads: List[Dict[str, Any]] = []
            for d in decisions:
                if d.get("action") == "run_counterfactuals":
                    cf_payloads = d.get("payload", {}).get("counterfactuals", [])
            if cf_payloads:
                cf_rows = [["Counterfactual Question", "Predicted dTV", "Measured dTV", "p-value"]]
                for cf in cf_payloads:
                    cf_rows.append(
                        [
                            str(cf.get("question", "")),
                            f"{cf.get('predicted_tv_change', 0.0):+.4f}",
                            f"{cf.get('measured_tv_change', 0.0):+.4f}",
                            f"{cf.get('p_value', 1.0):.4g}",
                        ]
                    )
                story.append(_make_table(cf_rows, col_widths=[3.2 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch]))
            else:
                story.append(Paragraph("No counterfactual runs attached to this experiment record.", body))

            # 9. Proposed Circuit Repair & 10. Verification Results
            story.append(Paragraph("9. Proposed Circuit Repairs & 10. Independent Verification", h2))
            if repairs:
                rep_rows = [["Candidate", "Gates", "Depth", "TV After", "Equiv", "Verification Status"]]
                for r in repairs:
                    rep_rows.append(
                        [
                            str(r["candidate_name"])[:38],
                            f"{r['gates_before']}->{r['gates_after']}",
                            f"{r['depth_before']}->{r['depth_after']}",
                            f"{r['tv_after']:.4f}",
                            "PASS" if r["equivalence_passed"] else "FAIL",
                            str(r["verification_status"]),
                        ]
                    )
                story.append(_make_table(rep_rows, col_widths=[2.1 * inch, 0.7 * inch, 0.7 * inch, 0.8 * inch, 0.6 * inch, 1.6 * inch]))
            else:
                story.append(Paragraph("No repair candidates recorded.", body))

            # 11. Statistical & Multi-Agent Audit Summary
            story.append(Paragraph("11. Multi-Agent Audit Trail & Statistical Summary", h2))
            if decisions:
                dec_rows = [["Step", "Agent", "Decision Summary", "Disagreement"]]
                for d in decisions:
                    dec_rows.append(
                        [
                            str(d["step_order"]),
                            str(d["agent_name"]),
                            str(d["decision_summary"])[:140],
                            "YES: " + str(d["disagreement_note"])[:60] if d["disagreement_flag"] else "No",
                        ]
                    )
                story.append(_make_table(dec_rows, col_widths=[0.5 * inch, 1.7 * inch, 3.1 * inch, 1.2 * inch]))

            # 12. Limitations & 13. Conclusion
            story.append(Paragraph("12. Limitations", h2))
            story.append(
                Paragraph(
                    "1. Classical simulation uses Cirq DensityMatrixSimulator bounded to <=10 qubits.<br/>"
                    "2. Distribution metrics (TV, Hellinger, classical fidelity) evaluate computational-basis "
                    "probabilities rather than full tomographic quantum state fidelity.<br/>"
                    "3. Readout calibration assumes factorizable per-qubit readout confusion matrices.<br/>"
                    "4. Held-out verification tests synthetic unseen noise models rather than physical QPU drift.",
                    body,
                )
            )
            story.append(Paragraph("13. Conclusion & Reproducibility Manifest", h2))
            verified_top = next(
                (r for r in repairs if r["verification_status"] in {"VERIFIED_IMPROVEMENT", "PARTIAL_IMPROVEMENT"}),
                None,
            )
            conclusion_txt = (
                f"Verified repair selected: <b>{verified_top['candidate_name']}</b> "
                f"({verified_top['verification_status']}, TV {verified_top['tv_before']:.4f} -> {verified_top['tv_after']:.4f})."
                if verified_top
                else "No candidate repair achieved independent statistical verification; baseline circuit retained."
            )
            qasm3_snippet = ""
            try:
                src_qasm = verified_top["repaired_qasm"] if verified_top else exp["circuit_qasm"]
                sp_rep = parse_qasm2_safe(src_qasm, name="verified_circuit")
                qasm3_snippet = "<br/><b>Portable OpenQASM 3.0 Excerpt:</b><br/>" + "<br/>".join(
                    circuit_to_qasm3(sp_rep.circuit).splitlines()[:8]
                )
            except Exception:
                qasm3_snippet = ""

            story.append(
                Paragraph(
                    f"{conclusion_txt}<br/>Reproducibility: seed={exp['seed']}, shots={exp['shots']}, "
                    f"noise={exp['noise_type']}, Q-TRACE v{self.settings.version}.{qasm3_snippet}",
                    body,
                )
            )

            doc = SimpleDocTemplate(
                str(output_path),
                pagesize=letter,
                rightMargin=0.6 * inch,
                leftMargin=0.6 * inch,
                topMargin=0.6 * inch,
                bottomMargin=0.6 * inch,
            )
            doc.build(story)

        return output_path
