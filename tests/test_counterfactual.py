"""Unit tests for the Counterfactual Experiment Engine."""

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import build_bell_state
from intelligence.counterfactual_engine import CounterfactualEngine


def test_counterfactual_noise_reduction_and_circuit_simplification():
    engine = CounterfactualEngine()
    red = build_bell_state(redundant_pattern=True)
    clean = build_bell_state(redundant_pattern=False)
    noise = NoiseConfig.from_preset(NoiseType.DEPOLARIZING, strength=0.06, measurement_prob=0.04)

    cf_noise = engine.run_noise_reduction_counterfactual(
        red, noise, target_parameter="all_noise", reduction_fraction=0.75, shots=1024, seed=21, num_seeds=4
    )
    assert cf_noise.measured_tv_change < -0.05
    assert cf_noise.counterfactual_metrics.tv_distance < cf_noise.baseline_metrics.tv_distance
    assert cf_noise.p_value < 0.05

    cf_circ = engine.run_circuit_transformation_counterfactual(
        red, clean, noise, description="Remove redundant self-inverse pairs", shots=1024, seed=21, num_seeds=4
    )
    assert cf_circ.measured_tv_change < -0.02
    assert cf_circ.experimental_conditions["gates_after"] < cf_circ.experimental_conditions["gates_before"]

    cf_swap = engine.run_noise_model_swap_counterfactual(
        clean, noise, new_noise_type=NoiseType.AMPLITUDE_DAMPING, strength=0.05, shots=1024, seed=21, num_seeds=3
    )
    assert cf_swap.intervention_type == "noise_model_change"
    assert len(cf_swap.counterfactual_counts) > 0
