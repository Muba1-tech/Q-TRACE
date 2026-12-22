"""Typed experiment, noise, and multi-objective configuration schemas (pure-Python dataclasses)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class SupportedAlgorithm(str, Enum):
    BELL_STATE = "bell_state"
    GHZ_STATE = "ghz_state"
    TELEPORTATION = "quantum_teleportation"
    DEUTSCH_JOZSA = "deutsch_jozsa"
    GROVER_SEARCH = "grover_search"
    QFT = "quantum_fourier_transform"
    QEC_REPETITION = "qec_repetition_code"
    QAOA_MAXCUT = "qaoa_maxcut"
    BERNSTEIN_VAZIRANI = "bernstein_vazirani"
    SUPERDENSE_CODING = "superdense_coding"
    HALF_ADDER = "quantum_half_adder"
    GROVER_SUDOKU = "grover_sudoku"
    CUSTOM = "custom"


class NoiseType(str, Enum):
    NONE = "none"
    BIT_FLIP = "bit_flip"
    PHASE_FLIP = "phase_flip"
    DEPOLARIZING = "depolarizing"
    AMPLITUDE_DAMPING = "amplitude_damping"
    PHASE_DAMPING = "phase_damping"
    MEASUREMENT = "measurement"
    COMPOSITE = "composite"


def _clamp_prob(val: float, max_val: float, name: str) -> float:
    fval = float(val)
    if fval < 0.0 or fval > max_val:
        raise ValueError(f"{name} ({fval}) must be in [0.0, {max_val}].")
    return fval


@dataclass
class NoiseConfig:
    """Validated quantum noise configuration across all supported physical error channels."""

    noise_type: NoiseType = NoiseType.DEPOLARIZING
    bit_flip_prob: float = 0.0
    phase_flip_prob: float = 0.0
    single_qubit_depolarizing: float = 0.01
    two_qubit_depolarizing: float = 0.03
    amplitude_damping_gamma: float = 0.0
    phase_damping_gamma: float = 0.0
    measurement_error_prob: float = 0.02
    label: str = "default_noise"

    def __post_init__(self) -> None:
        if isinstance(self.noise_type, str):
            self.noise_type = NoiseType(self.noise_type)
        self.bit_flip_prob = _clamp_prob(self.bit_flip_prob, 0.5, "bit_flip_prob")
        self.phase_flip_prob = _clamp_prob(self.phase_flip_prob, 0.5, "phase_flip_prob")
        self.single_qubit_depolarizing = _clamp_prob(
            self.single_qubit_depolarizing, 0.5, "single_qubit_depolarizing"
        )
        self.two_qubit_depolarizing = _clamp_prob(
            self.two_qubit_depolarizing, 0.75, "two_qubit_depolarizing"
        )
        self.amplitude_damping_gamma = _clamp_prob(
            self.amplitude_damping_gamma, 0.5, "amplitude_damping_gamma"
        )
        self.phase_damping_gamma = _clamp_prob(
            self.phase_damping_gamma, 0.5, "phase_damping_gamma"
        )
        self.measurement_error_prob = _clamp_prob(
            self.measurement_error_prob, 0.5, "measurement_error_prob"
        )

    @classmethod
    def from_preset(
        cls,
        noise_type: NoiseType | str,
        strength: float = 0.02,
        two_qubit_multiplier: float = 2.5,
        measurement_prob: Optional[float] = None,
    ) -> "NoiseConfig":
        """Build a single-channel or composite noise profile from a scalar strength."""
        nt = NoiseType(noise_type) if isinstance(noise_type, str) else noise_type
        s = max(0.0, min(0.45, float(strength)))
        s2 = max(0.0, min(0.70, s * two_qubit_multiplier))
        meas = s if measurement_prob is None else max(0.0, min(0.45, float(measurement_prob)))

        if nt == NoiseType.NONE:
            return cls(
                noise_type=NoiseType.NONE,
                single_qubit_depolarizing=0.0,
                two_qubit_depolarizing=0.0,
                measurement_error_prob=0.0,
                label="noiseless",
            )
        if nt == NoiseType.BIT_FLIP:
            return cls(
                noise_type=NoiseType.BIT_FLIP,
                bit_flip_prob=s,
                single_qubit_depolarizing=0.0,
                two_qubit_depolarizing=0.0,
                measurement_error_prob=0.0 if measurement_prob is None else meas,
                label=f"bit_flip_{s:.4f}",
            )
        if nt == NoiseType.PHASE_FLIP:
            return cls(
                noise_type=NoiseType.PHASE_FLIP,
                phase_flip_prob=s,
                single_qubit_depolarizing=0.0,
                two_qubit_depolarizing=0.0,
                measurement_error_prob=0.0 if measurement_prob is None else meas,
                label=f"phase_flip_{s:.4f}",
            )
        if nt == NoiseType.DEPOLARIZING:
            return cls(
                noise_type=NoiseType.DEPOLARIZING,
                single_qubit_depolarizing=s,
                two_qubit_depolarizing=s2,
                measurement_error_prob=0.0 if measurement_prob is None else meas,
                label=f"depolarizing_{s:.4f}",
            )
        if nt == NoiseType.AMPLITUDE_DAMPING:
            return cls(
                noise_type=NoiseType.AMPLITUDE_DAMPING,
                amplitude_damping_gamma=s,
                single_qubit_depolarizing=0.0,
                two_qubit_depolarizing=0.0,
                measurement_error_prob=0.0 if measurement_prob is None else meas,
                label=f"amplitude_damping_{s:.4f}",
            )
        if nt == NoiseType.PHASE_DAMPING:
            return cls(
                noise_type=NoiseType.PHASE_DAMPING,
                phase_damping_gamma=s,
                single_qubit_depolarizing=0.0,
                two_qubit_depolarizing=0.0,
                measurement_error_prob=0.0 if measurement_prob is None else meas,
                label=f"phase_damping_{s:.4f}",
            )
        if nt == NoiseType.MEASUREMENT:
            return cls(
                noise_type=NoiseType.MEASUREMENT,
                single_qubit_depolarizing=0.0,
                two_qubit_depolarizing=0.0,
                measurement_error_prob=meas,
                label=f"measurement_{meas:.4f}",
            )
        return cls(
            noise_type=NoiseType.COMPOSITE,
            bit_flip_prob=s * 0.25,
            phase_flip_prob=s * 0.25,
            single_qubit_depolarizing=s,
            two_qubit_depolarizing=s2,
            amplitude_damping_gamma=s * 0.5,
            phase_damping_gamma=s * 0.5,
            measurement_error_prob=meas,
            label=f"composite_{s:.4f}",
        )

    def effective_intensity(self) -> float:
        return float(
            self.bit_flip_prob
            + self.phase_flip_prob
            + self.single_qubit_depolarizing
            + 0.5 * self.two_qubit_depolarizing
            + self.amplitude_damping_gamma
            + self.phase_damping_gamma
            + self.measurement_error_prob
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["noise_type"] = self.noise_type.value
        return d


@dataclass
class ObjectiveWeights:
    """Weights for J(C) = alpha*L(C) + beta*D(C) + gamma*G(C) + delta*R(C) + eps*E(C)."""

    alpha_fidelity_loss: float = 0.45
    beta_depth: float = 0.20
    gamma_gate_count: float = 0.15
    delta_noise_sensitivity: float = 0.15
    epsilon_execution_cost: float = 0.05

    def __post_init__(self) -> None:
        for name in (
            "alpha_fidelity_loss",
            "beta_depth",
            "gamma_gate_count",
            "delta_noise_sensitivity",
            "epsilon_execution_cost",
        ):
            _clamp_prob(getattr(self, name), 1.0, name)
        total = (
            self.alpha_fidelity_loss
            + self.beta_depth
            + self.gamma_gate_count
            + self.delta_noise_sensitivity
            + self.epsilon_execution_cost
        )
        if total <= 0.0:
            raise ValueError("Sum of multi-objective weights must be positive.")

    def normalized(self) -> "ObjectiveWeights":
        total = (
            self.alpha_fidelity_loss
            + self.beta_depth
            + self.gamma_gate_count
            + self.delta_noise_sensitivity
            + self.epsilon_execution_cost
        )
        return ObjectiveWeights(
            alpha_fidelity_loss=self.alpha_fidelity_loss / total,
            beta_depth=self.beta_depth / total,
            gamma_gate_count=self.gamma_gate_count / total,
            delta_noise_sensitivity=self.delta_noise_sensitivity / total,
            epsilon_execution_cost=self.epsilon_execution_cost / total,
        )

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class ExperimentSpec:
    """Top-level specification for a reproducible Q-TRACE experiment run."""

    algorithm: SupportedAlgorithm = SupportedAlgorithm.BELL_STATE
    num_qubits: int = 2
    shots: int = 2048
    seed: int = 42
    noise_config: NoiseConfig = field(default_factory=NoiseConfig)
    objective_weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    qasm_source: Optional[str] = None
    notes: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.algorithm, str):
            self.algorithm = SupportedAlgorithm(self.algorithm)
        if not (1 <= int(self.num_qubits) <= 10):
            raise ValueError("num_qubits must be in [1, 10].")
        if not (100 <= int(self.shots) <= 20000):
            raise ValueError("shots must be in [100, 20000].")
        if int(self.seed) < 0:
            raise ValueError("seed must be non-negative.")
