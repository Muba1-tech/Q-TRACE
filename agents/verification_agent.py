"""Agent 9: Scientific Verification Agent (independent auditor with veto authority)."""

from __future__ import annotations

from typing import Optional

from agents.base_agent import BaseAgent, SharedExperimentState
from verification.verification_engine import VerificationEngine


class ScientificVerificationAgent(BaseAgent):
    name = "Agent 9: Scientific Verification Agent"

    def __init__(self, verification_engine: Optional[VerificationEngine] = None) -> None:
        self.verifier = verification_engine or VerificationEngine()

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        reports = {}
        verified_candidates = []
        disagreements = []

        for idx, cand in enumerate(state.repair_candidates):
            rep = self.verifier.verify_candidate(
                baseline_spec=state.spec,
                candidate_spec=cand.spec,
                noise_config=state.noise_config,
                postprocess_fn=cand.postprocess_fn,
                shots=min(1024, state.shots),
                base_seed=state.seed + 2000 + idx * 50,
                num_seeds=state.num_verification_seeds,
            )
            reports[cand.strategy] = rep
            if rep.status in {"VERIFIED_IMPROVEMENT", "PARTIAL_IMPROVEMENT"}:
                verified_candidates.append((cand, rep))

            # Log formal disagreement if Optimization Agent's top proposal is not verified
            if idx == 0 and rep.status not in {"VERIFIED_IMPROVEMENT", "PARTIAL_IMPROVEMENT"}:
                disagreements.append(
                    f"Vetoed Optimization Agent top proposal '{cand.candidate_name}': status={rep.status} ({rep.rationale})"
                )

        state.verification_reports = reports
        if verified_candidates:
            # Prefer VERIFIED_IMPROVEMENT over PARTIAL_IMPROVEMENT, then lowest J(C)
            verified_candidates.sort(
                key=lambda pair: (
                    0 if pair[1].status == "VERIFIED_IMPROVEMENT" else 1,
                    pair[0].objective_score,
                )
            )
            state.selected_verified_repair = verified_candidates[0][0]
        else:
            state.selected_verified_repair = None

        counts_by_status: dict[str, int] = {}
        for rep in reports.values():
            counts_by_status[rep.status] = counts_by_status.get(rep.status, 0) + 1

        state.log_decision(
            agent_name=self.name,
            action="independent_verification",
            summary=(
                f"Audited {len(reports)} repair candidates independently. Status breakdown: {counts_by_status}. "
                + (
                    f"Approved: '{state.selected_verified_repair.candidate_name}'."
                    if state.selected_verified_repair
                    else "No candidate achieved verified improvement; keeping baseline."
                )
            ),
            payload={
                "status_counts": counts_by_status,
                "approved_strategy": state.selected_verified_repair.strategy if state.selected_verified_repair else None,
            },
            disagreement_flag=bool(disagreements),
            disagreement_note=" | ".join(disagreements),
        )
        return state
