"""Unit tests for Autonomous Repair Engine, multi-objective scoring, and mitigation."""

from config.experiment_config import NoiseConfig, NoiseType, ObjectiveWeights
from core.circuit_parser import build_bell_state, build_ghz_state
from intelligence.optimization_engine import OptimizationEngine
from mitigation.mitigation_manager import MitigationManager


def test_optimization_reduces_redundant_gates_and_preserves_equivalence():
    red_bell = build_bell_state(redundant_pattern=True)
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.05, measurement_prob=0.04)
    engine = OptimizationEngine()
    candidates = engine.generate_and_rank_candidates(
        red_bell,
        noise_config=noise,
        weights=ObjectiveWeights(),
        shots=1024,
        seed=42,
        include_mitigation=True,
    )
    assert len(candidates) >= 4
    # Every candidate must pass exact equivalence
    assert all(c.equivalence_passed for c in candidates)
    assert all(c.process_fidelity > 0.999999 for c in candidates)

    # Structural cancellation/fusion candidates must reduce gate count from 8 -> <= 3
    structural = [c for c in candidates if c.mitigation_mode is None]
    assert any(c.analysis.gate_count <= 3 for c in structural)
    assert candidates[0].objective_score <= structural[-1].objective_score + 1.0


def test_mitigation_manager_evaluates_rem_and_zne():
    ghz = build_ghz_state(num_qubits=3)
    noise = NoiseConfig(
        noise_type=NoiseType.COMPOSITE,
        single_qubit_depolarizing=0.02,
        two_qubit_depolarizing=0.04,
        measurement_error_prob=0.10,
    )
    mm = MitigationManager()
    evals = mm.evaluate_all_methods(ghz, noise, shots=1024, seed=42)
    assert len(evals) == 5
    # Readout or Combined mitigation must substantially reduce TV distance
    best = evals[0]
    assert best.tv_reduction > 0.05
    assert best.shots_overhead > 0
