"""Unit tests for EquivalenceChecker and independent VerificationEngine."""

import cirq

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import CircuitSpec, build_bell_state
from intelligence.optimization_engine import OptimizationEngine
from verification.equivalence_checker import EquivalenceChecker
from verification.verification_engine import VerificationEngine


def test_equivalence_checker_rejects_broken_circuit():
    bell = build_bell_state(redundant_pattern=False)
    q = cirq.LineQubit.range(2)
    # Intentionally wrong transformation: drops CNOT, producing |+0> instead of Bell state
    broken = cirq.Circuit(cirq.H(q[0]), cirq.measure(*q, key="m"))
    broken_spec = CircuitSpec(
        circuit=broken,
        algorithm="bell_state",
        name="Broken Bell",
        description="Invalid circuit missing CNOT.",
        expected_outcomes={"00", "11"},
    )

    checker = EquivalenceChecker()
    eq = checker.verify(bell.circuit, broken)
    assert not eq.passed
    assert eq.process_fidelity < 0.9

    verifier = VerificationEngine()
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.05)
    report = verifier.verify_candidate(bell, broken_spec, noise, shots=512, num_seeds=3)
    assert report.status == "FUNCTIONALITY_CHANGED"


def test_verification_engine_verifies_real_repair_and_heldout_generalization():
    red_bell = build_bell_state(redundant_pattern=True)
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.06, measurement_prob=0.05)

    opt = OptimizationEngine()
    candidates = opt.generate_and_rank_candidates(
        red_bell, noise_config=noise, shots=1024, seed=42, include_mitigation=True
    )
    best = candidates[0]

    verifier = VerificationEngine()
    report = verifier.verify_candidate(
        baseline_spec=red_bell,
        candidate_spec=best.spec,
        noise_config=noise,
        postprocess_fn=best.postprocess_fn,
        shots=1024,
        base_seed=2000,
        num_seeds=4,
    )
    assert report.equivalence.passed
    assert report.status in {"VERIFIED_IMPROVEMENT", "PARTIAL_IMPROVEMENT"}
    assert report.statistics is not None
    assert report.statistics.tv_delta_mean < 0.0
    assert report.statistics.heldout_tv_delta_mean < 0.0
