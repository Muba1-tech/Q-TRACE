# Q-TRACE Research Methodology

## 1. Core Research Question
> *"Can an autonomous causal intelligence system identify experimentally supported causes of quantum circuit performance degradation, generate counterfactual experiments, recommend circuit improvements, and independently verify whether those improvements actually work?"*

## 2. Counterfactual Causal Quantum Repair Engine (CCQRE) Pipeline
1. **Step 1 — Circuit Representation**: Parse circuit safely (preset, structured gate JSON, or OpenQASM 2.0) into a Cirq `Circuit`, extracting qubit count, unitary depth, 1Q/2Q/3Q gate counts, topological gate dependencies, qubit interaction graph metrics, and local redundancy candidates.
2. **Step 2 — Controlled Noise Injection**: Configure reproducible Kraus/Pauli error channels (`bit_flip`, `phase_flip`, `depolarizing`, `amplitude_damping`, `phase_damping`, `measurement`, or `composite`) with fixed random seeds and bounded shots.
3. **Step 3 — Failure Characterization**: Compare ideal statevector-sampled counts with noisy density-matrix counts via TV distance, Hellinger distance, classical fidelity, algorithmic success probability, and deterministic severity grading (`NONE` to `CRITICAL`).
4. **Step 4 — Causal Dependency Construction**: Construct a NetworkX DAG connecting circuit geometry, noise parameters, physical error mechanisms, and output degradation. Separate observational correlation (confounded across runs) from interventional causal evidence.
5. **Step 5 — Controlled Interventions & Counterfactual Experimentation**: Run paired-seed `do(X_i = x')` ablations and counterfactual worlds (noise reduction, channel swap, circuit simplification, readout mitigation), reporting Average Treatment Effect ($\widehat{\text{ATE}}$), 95% confidence intervals, and paired $p$-values.
6. **Step 6 — Autonomous Circuit Repair**: Generate candidate transformations (self-inverse cancellation, 1Q PhXZ fusion, commutation/Z-ejection, ASAP scheduling) and hybrid mitigation protocols (tensored readout inversion, Mitiq ZNE). Screen every circuit strictly via exact `complex128` unitary & statevector equivalence before ranking by normalized multi-objective cost $J(C)$.
7. **Step 7 — Independent Verification**: A decoupled verification agent re-evaluates equivalence, runs independent multi-seed statistical replication ($t$-test + Wilcoxon), tests generalization under unseen held-out noise channels, and assigns a formal verdict (`VERIFIED_IMPROVEMENT`, `PARTIAL_IMPROVEMENT`, `NO_SIGNIFICANT_IMPROVEMENT`, `FUNCTIONALITY_CHANGED`, or `INSUFFICIENT_EVIDENCE`).
8. **Step 8 — Research Evidence Generation**: Persist full experiment, intervention, repair, and multi-agent disagreement logs to SQLite and compile reproducible ReportLab PDF artifacts.

## 3. Multi-Agent Separation of Powers
- **Deterministic Core**: All quantum simulation, metric math, causal ATE estimation, equivalence checking, and statistical tests are deterministic programmatic agents — LLMs are never trusted to perform quantum math.
- **No Self-Approval**: Agent 7 (`CircuitOptimizationAgent`) proposes ranked repairs but has zero write authority over verification status; Agent 9 (`ScientificVerificationAgent`) exercises independent veto power and logs explicit disagreements whenever a top-ranked optimization fails statistical verification or held-out generalization.
- **Deduplication & Recovery**: Experiment configuration hashes prevent duplicate runs, and non-critical stages log recovery events without corrupting database transactions.
