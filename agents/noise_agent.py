"""Agent 2: Noise Intelligence Agent."""

from __future__ import annotations

from agents.base_agent import BaseAgent, SharedExperimentState


class NoiseIntelligenceAgent(BaseAgent):
    name = "Agent 2: Noise Intelligence Agent"

    def run(self, state: SharedExperimentState) -> SharedExperimentState:
        nc = state.noise_config
        fp = state.fingerprint()
        is_dup = fp in state.seen_fingerprints
        state.seen_fingerprints.add(fp)

        active_channels = []
        if nc.bit_flip_prob > 0:
            active_channels.append(f"bit_flip={nc.bit_flip_prob:.4f}")
        if nc.phase_flip_prob > 0:
            active_channels.append(f"phase_flip={nc.phase_flip_prob:.4f}")
        if nc.single_qubit_depolarizing > 0 or nc.two_qubit_depolarizing > 0:
            active_channels.append(
                f"depolarizing=(1Q:{nc.single_qubit_depolarizing:.4f}, 2Q:{nc.two_qubit_depolarizing:.4f})"
            )
        if nc.amplitude_damping_gamma > 0:
            active_channels.append(f"amp_damp={nc.amplitude_damping_gamma:.4f}")
        if nc.phase_damping_gamma > 0:
            active_channels.append(f"phase_damp={nc.phase_damping_gamma:.4f}")
        if nc.measurement_error_prob > 0:
            active_channels.append(f"readout={nc.measurement_error_prob:.4f}")

        state.noise_plan = {
            "fingerprint": fp,
            "duplicate_detected": is_dup,
            "noise_type": nc.noise_type.value,
            "effective_intensity": nc.effective_intensity(),
            "active_channels": active_channels,
            "seed": state.seed,
            "shots": state.shots,
        }
        state.log_decision(
            agent_name=self.name,
            action="configure_noise_experiment",
            summary=(
                f"Configured {nc.noise_type.value} noise (intensity={nc.effective_intensity():.4f}, "
                f"seed={state.seed}, shots={state.shots}); channels=[{', '.join(active_channels) or 'none'}]."
            ),
            payload=state.noise_plan,
        )
        return state
