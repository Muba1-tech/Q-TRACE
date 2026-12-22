# Q-TRACE Known Limitations & Scope Boundaries

1. **Classical Simulation Scaling**: Density-matrix simulation scales exponentially ($O(4^n)$ in state entries), so Q-TRACE enforces `MAX_QUBITS = 10` (`MAX_EQUIVALENCE_QUBITS = 8`) to maintain interactive responsiveness and avoid memory exhaustion.
2. **Computational-Basis Observables**: TV distance, Hellinger distance, and classical fidelity operate on projective $Z$-basis measurement outcomes rather than full quantum process/state tomography.
3. **Readout Calibration Assumption**: Tensored readout mitigation calibrates per-qubit $2 \times 2$ confusion matrices assuming factorizable single-qubit readout error (no correlated multi-qubit readout crosstalk).
4. **Synthetic Held-Out Noise**: Generalization checks test unseen synthetic noise channels and shifted intensities in Cirq rather than drifting physical QPU calibration data.
5. **Structural Repair Scope**: Equivalence-verified optimization targets gate cancellation, single-qubit PhXZ/unitary fusion, virtual-$Z$ ejection, and left-packed scheduling; it does not perform full hardware topology routing or arbitrary approximate synthesis.
6. **Environment Compatibility Note**: On Windows hosts enforcing Application Control (WDAC) over unsigned native extensions (`qiskit._accelerate`, `pydantic_core._pydantic_core`, `statsmodels.robust._qn`), Q-TRACE executes natively on the verified `Cirq 1.4.1` + `PennyLane 0.41.1` + `Mitiq 0.46.0` + `NetworkX 3.4.2` + `SciPy 1.15.2` stack.
