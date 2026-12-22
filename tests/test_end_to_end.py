"""End-to-end integration test for the full 10-agent CCQRE pipeline and PDF report generation."""

from pathlib import Path

from agents.orchestrator import QTraceOrchestrator
from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import build_bell_state
from database.db_manager import DatabaseManager
from database.experiment_repository import ExperimentRepository
from reports.report_generator import ResearchReportGenerator


def test_end_to_end_bell_state_pipeline_and_pdf_report(tmp_path: Path):
    db_file = tmp_path / "test_qtrace.db"
    db_mgr = DatabaseManager(database_url=f"sqlite:///{db_file.as_posix()}")
    repo = ExperimentRepository(db_manager=db_mgr)

    bell_spec = build_bell_state(redundant_pattern=True)
    noise_cfg = NoiseConfig.from_preset(NoiseType.COMPOSITE, strength=0.06)

    orchestrator = QTraceOrchestrator(repository=repo)
    state = orchestrator.run_full_pipeline(
        spec=bell_spec,
        noise_config=noise_cfg,
        shots=1024,
        seed=42,
        num_verification_seeds=3,
        persist=True,
        experiment_kind="integration_test",
        notes="End-to-end Bell state validation",
    )

    # Verify all 10 agents logged decisions
    assert len(state.decisions) == 10
    assert state.circuit_analysis is not None
    assert state.failure_metrics is not None
    assert state.failure_metrics.tv_distance > 0.05
    assert len(state.interventions) >= 2
    assert len(state.counterfactuals) >= 1
    assert len(state.repair_candidates) >= 4
    assert len(state.verification_reports) >= 4
    assert state.selected_verified_repair is not None
    assert state.research_summary["final_verdict"] in {
        "VERIFIED_IMPROVEMENT",
        "PARTIAL_IMPROVEMENT",
    }

    # Verify SQLite persistence and full bundle retrieval
    bundle = repo.get_experiment_bundle(state.experiment_id)
    assert bundle is not None
    assert len(bundle["interventions"]) == len(state.interventions)
    assert len(bundle["repairs"]) == len(state.repair_candidates)
    assert len(bundle["agent_decisions"]) == 10

    # Verify ReportLab PDF report generation
    pdf_path = tmp_path / f"report_{state.experiment_id}.pdf"
    gen = ResearchReportGenerator()
    out_pdf = gen.generate_pdf(bundle, output_path=pdf_path)
    assert out_pdf.exists()
    assert out_pdf.stat().st_size > 15_000
