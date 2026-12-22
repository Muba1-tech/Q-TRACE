"""Unit tests for all 6 quantum noise channels and noisy simulation reproducibility."""

import pytest

from config.experiment_config import NoiseConfig, NoiseType
from core.circuit_parser import build_deutsch_jozsa, build_ghz_state
from core.metrics import evaluate_distribution_metrics
from core.noise_engine import inject_noise
from core.quantum_simulator import QuantumSimulator


@pytest.mark.parametrize(
    "noise_type",
    [
        NoiseType.BIT_FLIP,
        NoiseType.PHASE_FLIP,
        NoiseType.DEPOLARIZING,
        NoiseType.AMPLITUDE_DAMPING,
        NoiseType.PHASE_DAMPING,
        NoiseType.MEASUREMENT,
        NoiseType.COMPOSITE,
    ],
)
def test_all_noise_channels_degrade_circuit_reproducibly(noise_type):
    sim = QuantumSimulator()
    spec = build_ghz_state(num_qubits=3)
    cfg = NoiseConfig.from_preset(noise_type, strength=0.12, measurement_prob=0.12)
    noisy_circ = inject_noise(spec.circuit, cfg)
    assert len(noisy_circ) >= len(spec.circuit)

    r1 = sim.run_noisy(spec.circuit, noise_config=cfg, shots=2048, seed=123)
    r2 = sim.run_noisy(spec.circuit, noise_config=cfg, shots=2048, seed=123)
    assert r1.counts == r2.counts

    if noise_type in {
        NoiseType.BIT_FLIP,
        NoiseType.DEPOLARIZING,
        NoiseType.AMPLITUDE_DAMPING,
        NoiseType.MEASUREMENT,
        NoiseType.COMPOSITE,
    }:
        ideal = sim.run_ideal(spec.circuit, shots=2048, seed=123)
        metrics = evaluate_distribution_metrics(ideal.counts, r1.counts, spec.expected_outcomes)
        assert metrics.tv_distance > 0.03


def test_phase_channels_degrade_superposition_interference_circuits():
    sim = QuantumSimulator()
    dj = build_deutsch_jozsa(num_qubits=3, balanced=True)
    ideal = sim.run_ideal(dj.circuit, shots=2048, seed=7)

    for ntype in (NoiseType.PHASE_FLIP, NoiseType.PHASE_DAMPING):
        cfg = NoiseConfig.from_preset(ntype, strength=0.15, measurement_prob=0.0)
        noisy = sim.run_noisy(dj.circuit, noise_config=cfg, shots=2048, seed=7)
        metrics = evaluate_distribution_metrics(ideal.counts, noisy.counts, dj.expected_outcomes)
        assert metrics.tv_distance > 0.10
        assert metrics.success_probability_noisy < metrics.success_probability_ideal
