"""Tests for Q-TRACE Flask REST API, headless CLI, and Postgres env configuration."""

from __future__ import annotations

import json
import time

from api.server import create_app
from config.settings import Settings
from database.db_manager import DatabaseManager
from database.experiment_repository import ExperimentRepository
import qtrace_cli


def test_settings_database_url_env_override(monkeypatch) -> None:
    pg_url = "postgresql+psycopg2://qtrace:secret@localhost:5432/qtrace_db"
    monkeypatch.setenv("QTRACE_DATABASE_URL", pg_url)
    cfg = Settings()
    assert cfg.database_url == pg_url


def test_flask_api_endpoints(tmp_path) -> None:
    db_file = (tmp_path / "api_test.db").as_posix()
    db_mgr = DatabaseManager(database_url=f"sqlite:///{db_file}")
    repo = ExperimentRepository(db_manager=db_mgr)
    app = create_app(repository=repo)
    client = app.test_client()

    # 1. Health check
    resp = client.get("/health")
    assert resp.status_code == 200
    health = resp.get_json()
    assert health["status"] == "ok"
    assert health["primary_backend"] == "cirq_local_density_matrix"
    assert "qiskit_adapter" in health

    # 2. Analyze endpoint
    resp = client.post(
        "/api/v1/analyze",
        json={"algorithm": "bell_state", "num_qubits": 2, "redundant_pattern": True},
    )
    assert resp.status_code == 200
    analyzed = resp.get_json()
    assert analyzed["algorithm"] == "bell_state"
    assert analyzed["analysis"]["gate_count"] >= 4
    assert "OPENQASM 3.0;" in analyzed["qasm3"]

    # 3. Synchronous CCQRE run with persistence into isolated temp DB
    resp = client.post(
        "/api/v1/run-ccqre",
        json={
            "algorithm": "bell_state",
            "num_qubits": 2,
            "redundant_pattern": True,
            "noise_type": "depolarizing",
            "strength": 0.05,
            "shots": 256,
            "seed": 42,
            "async": False,
            "persist": True,
        },
    )
    assert resp.status_code == 200
    sync_data = resp.get_json()
    exp_id = sync_data["experiment_id"]
    assert exp_id
    assert "final_verdict" in sync_data["research_summary"]

    # 4. Experiment listing and detail lookup
    resp = client.get("/api/v1/experiments")
    assert resp.status_code == 200
    listing = resp.get_json()
    assert any(row["experiment_id"] == exp_id for row in listing["experiments"])

    resp = client.get(f"/api/v1/experiments/{exp_id}")
    assert resp.status_code == 200
    assert resp.get_json()["experiment"]["experiment_id"] == exp_id

    assert client.get("/api/v1/experiments/EXP-DOES-NOT-EXIST").status_code == 404

    # 5. Asynchronous CCQRE job submission and polling
    resp = client.post(
        "/api/v1/run-ccqre",
        json={
            "algorithm": "bell_state",
            "num_qubits": 2,
            "redundant_pattern": True,
            "noise_type": "depolarizing",
            "strength": 0.05,
            "shots": 256,
            "seed": 43,
            "async": True,
            "persist": False,
        },
    )
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job_payload = None
    for _ in range(60):
        poll = client.get(f"/api/v1/jobs/{job_id}")
        assert poll.status_code == 200
        job_payload = poll.get_json()
        if job_payload["status"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(0.25)

    assert job_payload is not None
    assert job_payload["status"] == "COMPLETED"
    assert job_payload["final_verdict"]
    assert client.get("/api/v1/jobs/JOB-MISSING").status_code == 404


def test_cli_doctor_and_run(capsys) -> None:
    rc_doc = qtrace_cli.main(["doctor"])
    assert rc_doc == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["primary_backend"] == "cirq_local_density_matrix"
    assert "database_summary" in doc_out

    rc_run = qtrace_cli.main(
        [
            "run",
            "--algorithm",
            "bell_state",
            "--qubits",
            "2",
            "--noise",
            "depolarizing",
            "--strength",
            "0.05",
            "--shots",
            "256",
            "--seed",
            "42",
            "--redundant",
        ]
    )
    assert rc_run == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["experiment_id"]
    assert run_out["final_verdict"]
