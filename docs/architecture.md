# Q-TRACE Architecture & Phase 1 Design Plan

## 1. Project Identity
- **Name**: Q-TRACE
- **Full Title**: Counterfactual Causal Intelligence Framework for Autonomous Quantum Circuit Failure Diagnosis, Adaptive Optimization and Resilience Verification
- **Tagline**: *"Never Trust a Quantum Result. Diagnose. Intervene. Verify."*

## 2. System Architecture & Module Layout

```
Q-TRACE/
├── app.py                          # Streamlit multi-page application entry point
├── requirements.txt                # Pinned open-source dependencies
├── DEVELOPMENT_STATUS.md           # Live phase/module/test tracker
├── config/                         # Resource limits, theme, experiment configs
├── core/                           # Circuit parser, analyzer, Aer/PennyLane simulator, noise, metrics
├── intelligence/                   # Causal DAG, controlled interventions, counterfactuals, optimization
├── mitigation/                     # Readout calibration/inversion + ZNE (Mitiq + native)
├── verification/                   # Unitary/statevector equivalence + statistical validation + held-out tests
├── agents/                         # 10-agent deterministic pipeline + audit & disagreement logs
├── database/                       # SQLite + SQLAlchemy repository for experiments & decisions
├── visualization/                  # Dark-theme Plotly & Matplotlib scientific plots
├── reports/                        # ReportLab PDF experiment report generator
├── dashboard/                      # 10 interactive research views
├── experiments/                    # Reproducible benchmark suite & raw JSON outputs
├── tests/                          # Unit + end-to-end integration tests (pytest)
└── docs/                           # Architecture, math, methodology, experiments, limitations, patent research
```

## 3. Minimum Viable Research Contribution (MVRC)
The core scientific contribution of Q-TRACE is the **Counterfactual Causal Quantum Repair Engine (CCQRE)**, which separates:
1. **Observational Degradation Detection** (measuring ideal vs. noisy TVD, Hellinger distance, classical fidelity, and success probability),
2. **Causal Hypothesis & Graph Modeling** (explicitly distinguishing observational correlation from interventional causal attribution in a NetworkX DAG),
3. **Controlled Counterfactual Intervention** (`do(X = x')` experiments on noise intensity, noise channel type, circuit depth, gate decompositions, and readout mitigation with paired random seeds),
4. **Constrained Multi-Objective Circuit Repair** (optimizing normalized fidelity loss, depth, gate count, execution cost, and measured noise sensitivity), and
5. **Independent Semantic & Statistical Verification** (requiring exact unitary/statevector equivalence within $\epsilon = 10^{-8}$, multi-seed paired statistical testing, and generalization on held-out noise models before approving any repair).

## 4. Mathematical Foundation of the Causal Intervention Engine
Let $C$ denote a parameterized or discrete quantum circuit and $\mathcal{N}(\theta)$ denote a noise model with parameter vector $\theta = (p_{\text{bf}}, p_{\text{pf}}, p_{\text{dep}}, \gamma_{\text{amp}}, \gamma_{\text{phase}}, p_{\text{ro}})$.

For a given observable quality metric $Y$ (e.g., Total Variation Distance $\text{TV}(P_{\text{ideal}}, P_{\text{noisy}})$ or algorithm success probability $P_{\text{succ}}$):
- **Observational Association**: $\text{Corr}(X_i, Y)$ across historical runs does **not** establish causality because circuit depth $D(C)$, two-qubit gate count $G_{2q}(C)$, and total gate count $G(C)$ act as common confounders.
- **Controlled Intervention ($do(X_i = x')$)**: Keeping circuit $C$, shot count $S$, and random seed $s$ fixed (or paired across $K$ seeds $\{s_1, \dots, s_K\}$), we replace factor $X_i$ with $x'$ while holding all other intervenable factors $X_{-i}$ constant.
- **Estimated Average Causal Effect (ACE / ATE)**:
  $$\widehat{\text{ATE}}(X_i: x_0 \to x') = \frac{1}{K} \sum_{k=1}^{K} \left[ Y\big(do(X_i = x'), s_k\big) - Y\big(do(X_i = x_0), s_k\big) \right]$$
- **Uncertainty Quantification**: Standard error $\text{SE} = s_d / \sqrt{K}$ over paired differences $d_k = Y_k(x') - Y_k(x_0)$, $95\%$ Student-$t$ / bootstrap confidence interval, and two-sided paired $t$-test / Wilcoxon signed-rank $p$-value.
- **Counterfactual Prediction vs. Measured Counterfactual**: For a structural repair $C \to C'$, Q-TRACE records the *predicted* effect from local sensitivity gradients and the *executed* counterfactual outcome $Y(C', \mathcal{N}, s_k)$ side by side.

## 5. Equivalence-Validatable Circuit Transformations
Every candidate transformation $C \mapsto C'$ produced by the Autonomous Repair Engine is validated **before** performance ranking:
1. **Adjacent Self-Inverse Gate Cancellation**: $H\cdot H = I$, $X\cdot X = I$, $Y\cdot Y = I$, $Z\cdot Z = I$, $\text{CX}_{ab}\cdot \text{CX}_{ab} = I$, $\text{CZ}_{ab}\cdot \text{CZ}_{ab} = I$.
2. **Commutation + Cancellation Across Disjoint/Commuting Subcircuits**: e.g., $Z$ commutes with control of $\text{CX}$; $X$ commutes with target of $\text{CX}$; single-qubit rotations on distinct qubits commute.
3. **Single-Qubit Rotation Merging**: $R_z(\theta_1) R_z(\theta_2) = R_z(\theta_1 + \theta_2)$ (and similarly for $R_x, R_y$), removing near-zero rotations $|\theta \bmod 2\pi| < 10^{-9}$.
4. **Basis Synthesis / Transpiler Equivalence Passes**: Qiskit `Optimize1qGatesDecomposition`, `CommutativeCancellation`, and `ConsolidateBlocks` at bounded optimization levels (1–3), tracking qubit permutation if any.
5. **Exact Equivalence Criterion**:
   - Strip final measurements/barriers to extract unitary $U(C)$ and $U(C')$ via `qiskit.quantum_info.Operator` (for $n \le 8$ qubits).
   - Compute global-phase-invariant Hilbert-Schmidt process fidelity:
     $$F_{\text{proc}}(U, U') = \frac{\left|\text{Tr}(U^\dagger U')\right|^2}{2^{2n}}$$
   - Require $1 - F_{\text{proc}}(U, U') < 10^{-8}$ **and** ideal statevector overlap $|\langle \psi(C) | \psi(C') \rangle|^2 > 1 - 10^{-8}$ on $|0\rangle^{\otimes n}$ (plus random basis probes when needed).
   - Any transformation failing this check is immediately labeled `FUNCTIONALITY_CHANGED` and rejected.

## 6. Technical Risks & Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| Exponential memory in statevector/density-matrix simulation | App crash on large circuits | Enforce `MAX_QUBITS=10`, `MAX_GATES=500`, `MAX_SHOTS=20000`, simulation timeout guard |
| Mitiq vs. Qiskit 1.4.6 API mismatch | ZNE runtime error | Verify `mitiq.interface.mitiq_qiskit` at runtime and maintain pure-Qiskit unitary folding ZNE fallback |
| Global `numpy<2.0` constraint | Conflicts with Torch/TF | Pin `numpy==1.26.4` and `qiskit<2.0` (`1.4.6`) |
| Windows Application Control blocking `pip.exe` | Package install failure | Use `python -m pip` and avoid running `.exe` wrappers |
| Confounding correlation with causation | Invalid scientific claims | Enforce paired-seed `do(...)` interventions and label observational graphs as hypothesized/interventional |

## 7. Implementation Roadmap (Phases 1–9)
1. **Phase 1**: Environment verification, architecture, roadmap, `requirements.txt`, `DEVELOPMENT_STATUS.md`.
2. **Phase 2**: `config/`, `database/`, `core/` (circuit parser/builder, analyzer, Aer + PennyLane simulator, 6 noise channels, metrics).
3. **Phase 3**: `intelligence/` (NetworkX causal DAG, DoWhy integration + paired interventional engine, counterfactual runner).
4. **Phase 4**: `mitigation/` (readout confusion-matrix mitigation, ZNE via Mitiq & folding), `verification/` (Operator/Statevector equivalence + statistical validation), `intelligence/optimization_engine.py`.
5. **Phase 5**: `agents/` (10 deterministic agents, shared `ExperimentState`, audit & disagreement log, strict verifier independence).
6. **Phase 6**: `visualization/`, `reports/`, `dashboard/`, `app.py` (dark scientific Streamlit UI across 10 navigation views).
7. **Phase 7**: `experiments/benchmark_suite.py` (real execution on Bell, GHZ, Grover, Deutsch-Jozsa, QFT + held-out noise).
8. **Phase 8**: Comprehensive pytest suite + end-to-end Bell State pipeline verification.
9. **Phase 9**: Full research & prior-art/patent documentation in `docs/` and `README.md`.
