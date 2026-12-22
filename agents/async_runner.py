"""Thread-safe asynchronous background job runner for non-blocking multi-agent orchestration."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Dict, Optional

from agents.base_agent import SharedExperimentState
from agents.orchestrator import QTraceOrchestrator
from config.experiment_config import NoiseConfig, ObjectiveWeights
from core.circuit_parser import CircuitSpec


@dataclass
class JobStatus:
    job_id: str
    status: str  # "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED"
    current_step: int = 0
    total_steps: int = 10
    current_agent: str = "Initializing"
    result: Optional[SharedExperimentState] = None
    error: Optional[str] = None


class BackgroundPipelineRunner:
    """Executes QTraceOrchestrator asynchronously with live step telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, JobStatus] = {}

    def submit(
        self,
        spec: CircuitSpec,
        noise_config: NoiseConfig,
        shots: int = 1024,
        seed: int = 42,
        objective_weights: Optional[ObjectiveWeights] = None,
        num_verification_seeds: int = 3,
        persist: bool = True,
    ) -> str:
        job_id = f"JOB-{uuid.uuid4().hex[:8].upper()}"
        with self._lock:
            self._jobs[job_id] = JobStatus(job_id=job_id, status="RUNNING")

        def _worker() -> None:
            def _progress(step: int, total: int, label: str) -> None:
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id].current_step = step
                        self._jobs[job_id].total_steps = total
                        self._jobs[job_id].current_agent = label

            try:
                orch = QTraceOrchestrator()
                state = orch.run_full_pipeline(
                    spec=spec,
                    noise_config=noise_config,
                    shots=shots,
                    seed=seed,
                    objective_weights=objective_weights,
                    num_verification_seeds=num_verification_seeds,
                    persist=persist,
                    on_step_progress=_progress,
                )
                with self._lock:
                    self._jobs[job_id].status = "COMPLETED"
                    self._jobs[job_id].result = state
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id].status = "FAILED"
                    self._jobs[job_id].error = str(exc)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return job_id

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            return self._jobs.get(job_id)
