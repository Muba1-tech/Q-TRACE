"""Quantum Protocols & Entropy Lab: QRNG Statistical Auditor, BB84 QKD Eavesdropper, Superdense Messenger."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cirq
import numpy as np
from scipy import stats

from config.experiment_config import NoiseConfig, NoiseType
from core.noise_engine import inject_noise


# ==============================================================================
# 1. TRUE QRNG, STATISTICAL RANDOMNESS AUDITOR & VON NEUMANN DEBIASER
# ==============================================================================

@dataclass
class BitstreamAudit:
    label: str
    num_bits: int
    zero_fraction: float
    one_fraction: float
    shannon_entropy: float
    chi2_stat: float
    chi2_p_value: float
    runs_count: int
    runs_z_score: float
    runs_p_value: float
    verdict: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "num_bits": self.num_bits,
            "zero_fraction": self.zero_fraction,
            "one_fraction": self.one_fraction,
            "shannon_entropy": self.shannon_entropy,
            "chi2_stat": self.chi2_stat,
            "chi2_p_value": self.chi2_p_value,
            "runs_count": self.runs_count,
            "runs_z_score": self.runs_z_score,
            "runs_p_value": self.runs_p_value,
            "verdict": self.verdict,
        }


def audit_bitstream(bits: str, label: str = "Bitstream") -> BitstreamAudit:
    """Run Shannon Entropy, Pearson Chi-Square uniformity, and Wald-Wolfowitz Runs independence tests."""
    n = len(bits)
    if n < 16:
        raise ValueError("Need at least 16 bits for statistical audit.")
    arr = np.fromiter((1 if c == "1" else 0 for c in bits), dtype=int)
    n1 = int(np.sum(arr))
    n0 = n - n1
    p0 = n0 / n
    p1 = n1 / n

    entropy = 0.0
    for p in (p0, p1):
        if p > 0:
            entropy -= p * math.log2(p)

    chi2_stat, chi2_p = stats.chisquare([n0, n1], f_exp=[n / 2.0, n / 2.0])

    # Wald-Wolfowitz Runs Test
    runs = 1 + int(np.sum(arr[1:] != arr[:-1]))
    if n0 == 0 or n1 == 0:
        z_runs, runs_p = 0.0, 0.0
    else:
        exp_runs = (2.0 * n0 * n1) / n + 1.0
        var_runs = (2.0 * n0 * n1 * (2.0 * n0 * n1 - n)) / (n * n * (n - 1.0))
        if var_runs <= 1e-12:
            z_runs, runs_p = 0.0, 1.0
        else:
            z_runs = (runs - exp_runs) / math.sqrt(var_runs)
            runs_p = float(2.0 * (1.0 - stats.norm.cdf(abs(z_runs))))

    passed = (float(chi2_p) > 0.05) and (float(runs_p) > 0.05)
    return BitstreamAudit(
        label=label,
        num_bits=n,
        zero_fraction=p0,
        one_fraction=p1,
        shannon_entropy=float(entropy),
        chi2_stat=float(chi2_stat),
        chi2_p_value=float(chi2_p),
        runs_count=runs,
        runs_z_score=float(z_runs),
        runs_p_value=float(runs_p),
        verdict="PASS" if passed else "FAIL",
    )


def von_neumann_extract(bits: str) -> str:
    """Classical Von Neumann pair extractor: 01 -> 0, 10 -> 1, discard 00 and 11."""
    out: List[str] = []
    for i in range(0, len(bits) - 1, 2):
        pair = bits[i : i + 2]
        if pair == "01":
            out.append("0")
        elif pair == "10":
            out.append("1")
    return "".join(out)


def rejection_sample_integers(bits: str, low: int, high: int) -> List[int]:
    """Convert raw uniform bits into unbiased integers in [low, high] via rejection sampling."""
    span = high - low + 1
    if span <= 1:
        return [low]
    bit_width = max(1, (span - 1).bit_length())
    vals: List[int] = []
    for i in range(0, len(bits) - bit_width + 1, bit_width):
        cand = int(bits[i : i + bit_width], 2)
        if cand < span:
            vals.append(low + cand)
    return vals


def run_qrng_benchmark(
    num_qubits: int = 8,
    shots: int = 1024,
    biased_amp_damp: float = 0.14,
    biased_readout: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate chronological bitstreams from Ideal QPU, Biased Noisy QPU, and Von Neumann Debiased QPU."""
    q = cirq.LineQubit.range(num_qubits)
    qc = cirq.Circuit([cirq.H(qi) for qi in q], cirq.measure(*q, key="m"))

    # 1. Ideal Simulator chronological shots
    ideal_sim = cirq.Simulator(seed=seed)
    id_res = ideal_sim.run(qc, repetitions=shots)
    ideal_bits = "".join("".join(str(int(b)) for b in row) for row in id_res.measurements["m"])

    # 2. Biased Noisy Simulator (T1 decay + asymmetric readout 1->0 bias modeled via amp_damp + bit_flip)
    noisy_ops: List[cirq.Operation] = [cirq.H(qi) for qi in q]
    for qi in q:
        if biased_amp_damp > 0:
            noisy_ops.append(cirq.amplitude_damp(biased_amp_damp).on(qi))
        if biased_readout > 0:
            # Asymmetric readout decay: amplitude_damp before measurement models |1> misread as |0>
            noisy_ops.append(cirq.amplitude_damp(biased_readout).on(qi))
    noisy_ops.append(cirq.measure(*q, key="m"))
    noisy_qc = cirq.Circuit(noisy_ops)
    dm_sim = cirq.DensityMatrixSimulator(seed=seed + 1)
    no_res = dm_sim.run(noisy_qc, repetitions=shots)
    noisy_bits = "".join("".join(str(int(b)) for b in row) for row in no_res.measurements["m"])

    # 3. Von Neumann Debiased stream
    debiased_bits = von_neumann_extract(noisy_bits)
    hex_key = ""
    if len(debiased_bits) >= 64:
        hex_key = hex(int(debiased_bits[:64], 2))[2:].zfill(16)
    unbiased_dice = rejection_sample_integers(debiased_bits, 1, 6)[:12]

    return {
        "ideal_audit": audit_bitstream(ideal_bits, "Ideal Quantum RNG").to_dict(),
        "noisy_audit": audit_bitstream(noisy_bits, "Biased Noisy QPU").to_dict(),
        "debiased_audit": (
            audit_bitstream(debiased_bits, "Von Neumann Debiased QPU").to_dict()
            if len(debiased_bits) >= 16
            else None
        ),
        "retention_ratio": len(debiased_bits) / max(1, len(noisy_bits)),
        "sample_hex_key_64bit": hex_key,
        "sample_quantum_dice_rolls": unbiased_dice,
    }


# ==============================================================================
# 2. BB84 QUANTUM KEY DISTRIBUTION & EAVESDROPPER DETECTOR
# ==============================================================================

def run_bb84_session(
    num_qubits: int = 128,
    p_eve: float = 0.0,
    channel_noise_prob: float = 0.0,
    sample_fraction: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Simulate a full BB84 session with optional Eve intercept-resend and channel noise."""
    rng = np.random.default_rng(seed)
    alice_bits = rng.integers(0, 2, size=num_qubits)
    alice_bases = rng.integers(0, 2, size=num_qubits)  # 0=Z, 1=X
    bob_bases = rng.integers(0, 2, size=num_qubits)
    eve_intercepts = rng.random(num_qubits) < p_eve
    eve_bases = rng.integers(0, 2, size=num_qubits)

    q0 = cirq.LineQubit(0)
    sim = cirq.DensityMatrixSimulator(seed=seed)
    bob_bits = np.zeros(num_qubits, dtype=int)

    for i in range(num_qubits):
        # Alice prepares qubit
        ops: List[cirq.Operation] = []
        if alice_bits[i] == 1:
            ops.append(cirq.X(q0))
        if alice_bases[i] == 1:
            ops.append(cirq.H(q0))

        # Channel noise
        if channel_noise_prob > 0.0:
            ops.append(cirq.depolarize(channel_noise_prob, n_qubits=1).on(q0))

        # Optional Eve intercept-resend
        if eve_intercepts[i]:
            eve_c = cirq.Circuit(ops)
            if eve_bases[i] == 1:
                eve_c.append(cirq.H(q0))
            eve_c.append(cirq.measure(q0, key="e"))
            e_bit = int(sim.run(eve_c, repetitions=1).measurements["e"][0][0])
            # Eve re-prepares fresh qubit in her measured state & basis
            ops = []
            if e_bit == 1:
                ops.append(cirq.X(q0))
            if eve_bases[i] == 1:
                ops.append(cirq.H(q0))

        # Bob measures in his random basis
        if bob_bases[i] == 1:
            ops.append(cirq.H(q0))
        ops.append(cirq.measure(q0, key="b"))
        bob_c = cirq.Circuit(ops)
        bob_bits[i] = int(sim.run(bob_c, repetitions=1).measurements["b"][0][0])

    # Basis sifting
    matching = np.where(alice_bases == bob_bases)[0]
    alice_sifted = [int(alice_bits[idx]) for idx in matching]
    bob_sifted = [int(bob_bits[idx]) for idx in matching]

    # Public check sample
    m_len = len(alice_sifted)
    k_check = max(1, min(m_len - 1, int(round(m_len * sample_fraction)))) if m_len > 2 else 0
    check_indices = set(rng.choice(m_len, size=k_check, replace=False).tolist()) if k_check > 0 else set()

    mismatches = sum(1 for idx in check_indices if alice_sifted[idx] != bob_sifted[idx])
    qber = (mismatches / k_check) if k_check > 0 else 0.0

    alice_final = [alice_sifted[idx] for idx in range(m_len) if idx not in check_indices]
    bob_final = [bob_sifted[idx] for idx in range(m_len) if idx not in check_indices]

    # 11% Shor-Preskill security bound
    safe = qber <= 0.11
    return {
        "num_qubits_sent": num_qubits,
        "sifted_key_length": m_len,
        "check_bits_sacrificed": k_check,
        "final_key_length": len(alice_final),
        "qber": float(qber),
        "security_threshold": 0.11,
        "verdict": "SAFE_KEY_ESTABLISHED" if safe else "ABORT_INTRUSION_DETECTED",
        "alice_key_preview": "".join(str(b) for b in alice_final[:32]),
        "bob_key_preview": "".join(str(b) for b in bob_final[:32]),
        "final_key_agreement": (
            sum(a == b for a, b in zip(alice_final, bob_final)) / max(1, len(alice_final))
        ),
    }


# ==============================================================================
# 3. SUPERDENSE CODING ASCII TEXT MESSENGER
# ==============================================================================

def run_superdense_messenger(
    text: str = "QTRACE",
    noise_config: Optional[NoiseConfig] = None,
    eve_intercept: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Encode an ASCII string 2 bits per qubit via Superdense Coding and decode at Bob."""
    clean_text = text[:24] if text else "QTRACE"
    bit_pairs: List[str] = []
    for ch in clean_text:
        b8 = format(ord(ch) & 0xFF, "08b")
        bit_pairs.extend([b8[i : i + 2] for i in range(0, 8, 2)])

    q = cirq.LineQubit.range(2)
    sim = cirq.DensityMatrixSimulator(seed=seed)
    decoded_pairs: List[str] = []

    for idx, pair in enumerate(bit_pairs):
        ops: List[cirq.Operation] = [cirq.H(q[0]), cirq.CNOT(q[0], q[1])]
        if pair[1] == "1":
            ops.append(cirq.X(q[0]))
        if pair[0] == "1":
            ops.append(cirq.Z(q[0]))
        if eve_intercept:
            # Eve intercepts q[0] mid-flight
            ops.append(cirq.measure(q[0], key="eve"))
        ops.extend([cirq.CNOT(q[0], q[1]), cirq.H(q[0]), cirq.measure(*q, key="m")])
        c = cirq.Circuit(ops)
        if noise_config is not None and noise_config.effective_intensity() > 0.0:
            c = inject_noise(c, noise_config)
        res = sim.run(c, repetitions=1)
        row = res.measurements["m"][0]
        decoded_pairs.append(f"{int(row[0])}{int(row[1])}")

    orig_bits = "".join(bit_pairs)
    recv_bits = "".join(decoded_pairs)
    bit_errors = sum(a != b for a, b in zip(orig_bits, recv_bits))
    ber = bit_errors / max(1, len(orig_bits))

    chars = []
    for i in range(0, len(recv_bits), 8):
        byte_val = int(recv_bits[i : i + 8], 2)
        chars.append(chr(byte_val) if 32 <= byte_val <= 126 else "?")
    decoded_text = "".join(chars)

    return {
        "input_text": clean_text,
        "decoded_text": decoded_text,
        "qubits_transmitted": len(bit_pairs),
        "classical_bits_conveyed": len(orig_bits),
        "bit_error_rate": float(ber),
        "exact_match": clean_text == decoded_text,
    }
