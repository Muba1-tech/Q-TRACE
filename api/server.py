"""Production REST API service for Q-TRACE (Flask, WDAC-safe, async job support)."""

from __future__ import annotations

import os
from typing import Optional

from flask import Flask, jsonify, request

from agents.async_runner import BackgroundPipelineRunner
from agents.orchestrator import QTraceOrchestrator
from config.experiment_config import NoiseConfig, NoiseType, SupportedAlgorithm
from config.settings import get_settings
from core.backend_adapter import CirqLocalBackend, OptionalQiskitBackend, circuit_to_qasm3
from core.circuit_analyzer import analyze_circuit
from core.circuit_parser import build_example_circuit, parse_qasm2_safe
from database.experiment_repository import ExperimentRepository


def create_app(repository: Optional[ExperimentRepository] = None) -> Flask:
    app = Flask("qtrace_api")
    repo = repository or ExperimentRepository()
    runner = BackgroundPipelineRunner()
    settings = get_settings()

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "app": settings.app_name,
                "version": settings.version,
                "primary_backend": CirqLocalBackend().backend_id,
                "qiskit_adapter": OptionalQiskitBackend().status_report(),
            }
        )

    @app.get("/api/v1/experiments")
    def list_experiments():
        limit = min(200, max(1, int(request.args.get("limit", 50))))
        algorithm = request.args.get("algorithm")
        noise_type = request.args.get("noise_type")
        return jsonify(
            {
                "summary": repo.get_dashboard_summary(),
                "experiments": repo.list_experiments(
                    algorithm=algorithm, noise_type=noise_type, limit=limit
                ),
            }
        )

    @app.get("/api/v1/experiments/<experiment_id>")
    def get_experiment(experiment_id: str):
        bundle = repo.get_experiment_bundle(experiment_id)
        if bundle is None:
            return jsonify({"error": f"Experiment '{experiment_id}' not found."}), 404
        return jsonify(bundle)

    @app.post("/api/v1/analyze")
    def analyze():
        body = request.get_json(silent=True) or {}
        try:
            if "qasm" in body and body["qasm"]:
                spec = parse_qasm2_safe(str(body["qasm"]), name=str(body.get("name", "api_qasm")))
            else:
                alg = str(body.get("algorithm", SupportedAlgorithm.BELL_STATE.value))
                nq = int(body.get("num_qubits", 3))
                red = bool(body.get("redundant_pattern", False))
                spec = build_example_circuit(alg, num_qubits=nq, redundant_pattern=red)
            an = analyze_circuit(spec.circuit)
            return jsonify(
                {
                    "circuit_name": spec.name,
                    "algorithm": spec.algorithm,
                    "analysis": an.to_dict(),
                    "qasm3": circuit_to_qasm3(spec.circuit),
                }
            )
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/v1/run-ccqre")
    def run_ccqre():
        body = request.get_json(silent=True) or {}
        try:
            if "qasm" in body and body["qasm"]:
                spec = parse_qasm2_safe(str(body["qasm"]), name=str(body.get("name", "api_qasm")))
            else:
                alg = str(body.get("algorithm", SupportedAlgorithm.BELL_STATE.value))
                nq = int(body.get("num_qubits", 3))
                red = bool(body.get("redundant_pattern", True))
                spec = build_example_circuit(alg, num_qubits=nq, redundant_pattern=red)

            ntype = NoiseType(str(body.get("noise_type", NoiseType.COMPOSITE.value)))
            strength = float(body.get("strength", 0.05))
            ncfg = NoiseConfig.from_preset(ntype, strength=strength)
            shots = int(body.get("shots", 1024))
            seed = int(body.get("seed", 42))
            is_async = bool(body.get("async", False))
            persist = bool(body.get("persist", True))

            if is_async:
                job_id = runner.submit(
                    spec=spec,
                    noise_config=ncfg,
                    shots=shots,
                    seed=seed,
                    num_verification_seeds=3,
                    persist=persist,
                )
                return jsonify({"job_id": job_id, "status": "RUNNING"}), 202

            orch = QTraceOrchestrator(repository=repo)
            state = orch.run_full_pipeline(
                spec=spec,
                noise_config=ncfg,
                shots=shots,
                seed=seed,
                num_verification_seeds=3,
                persist=persist,
                experiment_kind="api_ccqre",
            )
            return jsonify(
                {
                    "experiment_id": state.experiment_id,
                    "research_summary": state.research_summary,
                }
            )
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/v1/jobs/<job_id>")
    def get_job(job_id: str):
        st_obj = runner.get_status(job_id)
        if st_obj is None:
            return jsonify({"error": f"Job '{job_id}' not found."}), 404
        return jsonify(
            {
                "job_id": st_obj.job_id,
                "status": st_obj.status,
                "current_step": st_obj.current_step,
                "total_steps": st_obj.total_steps,
                "current_agent": st_obj.current_agent,
                "experiment_id": st_obj.result.experiment_id if st_obj.result else None,
                "final_verdict": st_obj.result.research_summary.get("final_verdict") if st_obj.result else None,
                "error": st_obj.error,
            }
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
