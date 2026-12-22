"""Headless CLI entrypoint for automated Q-TRACE diagnosis, benchmarking, and PDF reporting."""

from __future__ import annotations

import argparse
import json
import sys

from agents.orchestrator import QTraceOrchestrator
from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from core.backend_adapter import CirqLocalBackend, OptionalQiskitBackend
from core.circuit_parser import build_example_circuit
from database.experiment_repository import ExperimentRepository
from experiments.benchmark_suite import run_benchmark_suite, run_extended_research_benchmark
from reports.report_generator import ResearchReportGenerator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qtrace", description="Q-TRACE Autonomous Quantum Reliability CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the 10-agent CCQRE pipeline")
    p_run.add_argument("--algorithm", default=SupportedAlgorithm.BELL_STATE.value)
    p_run.add_argument("--qubits", type=int, default=3)
    p_run.add_argument("--noise", default=NoiseType.COMPOSITE.value)
    p_run.add_argument("--strength", type=float, default=0.05)
    p_run.add_argument("--shots", type=int, default=1024)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--redundant", action="store_true")
    p_run.add_argument("--pdf", action="store_true", help="Also generate ReportLab PDF")

    p_bench = sub.add_parser("benchmark", help="Run reproducible benchmark suite")
    p_bench.add_argument("--extended", action="store_true")

    sub.add_parser("doctor", help="Check installed backends and DB health")

    args = parser.parse_args(argv)

    if args.command == "doctor":
        repo = ExperimentRepository()
        print(
            json.dumps(
                {
                    "primary_backend": CirqLocalBackend().backend_id,
                    "qiskit_adapter": OptionalQiskitBackend().status_report(),
                    "database_summary": repo.get_dashboard_summary(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "run":
        spec = build_example_circuit(
            args.algorithm, num_qubits=args.qubits, redundant_pattern=args.redundant
        )
        ncfg = NoiseConfig.from_preset(NoiseType(args.noise), strength=args.strength)
        repo = ExperimentRepository()
        orch = QTraceOrchestrator(repository=repo)
        state = orch.run_full_pipeline(
            spec, ncfg, shots=args.shots, seed=args.seed, num_verification_seeds=3, persist=True
        )
        out = dict(state.research_summary)
        if args.pdf:
            bundle = repo.get_experiment_bundle(state.experiment_id)
            if bundle:
                out["pdf_report"] = str(ResearchReportGenerator().generate_pdf(bundle))
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "benchmark":
        df = run_benchmark_suite()
        print(df.to_string(index=False))
        if args.extended:
            print(json.dumps(run_extended_research_benchmark(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
