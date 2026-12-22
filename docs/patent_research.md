# Q-TRACE Research & Prior-Art / Patent Exploration

> [!IMPORTANT]
> This document records preliminary technical framing and honest prior-art differentiation for future academic publication and IP review. It does **not** constitute legal advice or assert patentability without formal counsel and external patent-database searches. Combining existing open-source tools alone is not patentable; any defensible claim must rest on a specific, non-obvious technical mechanism with reproducible empirical evidence.

## 1. Technical Problem Addressed
Existing quantum transpilers (e.g., Qiskit PassManager, Cirq Transformers, TKET) and error-mitigation toolkits (e.g., Mitiq) optimize circuits using fixed heuristic passes or apply mitigation unconditionally without:
1. Experimentally attributing *which* physical noise mechanism or structural redundancy caused an observed output degradation under confounding between circuit depth and noise intensity;
2. Executing paired-seed counterfactual evaluations prior to committing a repair; or
3. Coupling multi-objective candidate generation with an independent verification gate that tests both exact unitary equivalence and generalization under held-out unseen noise channels.

## 2. Prior-Art Landscape (Conceptual Categories)
1. **Standard Quantum Compiler Optimization**: Gate cancellation, commutation, template matching, and noise-aware qubit mapping (e.g., SABRE, TKET, Cirq optimizers). These optimize static cost heuristics (CNOT count/depth) without causal intervention attribution or post-optimization statistical verification on unseen noise.
2. **Quantum Error Mitigation Libraries**: Zero-Noise Extrapolation (ZNE), Probabilistic Error Cancellation (PEC), and Readout Error Mitigation (REM) in Mitiq and Qiskit Experiments. These mitigate fixed circuits rather than jointly diagnosing causal failure drivers across circuit structure and noise channels.
3. **Quantum Software Testing & Equivalence Checking**:ZX-calculus equivalence, decision-diagram equivalence (MQT QCEC), and differential/metamorphic circuit testing. These verify equivalence or detect bugs, rather than closing an autonomous diagnose-intervene-repair-verify loop.
4. **Causal Inference in Classical Software Debugging**: Statistical fault localization and causal root-cause analysis in distributed systems/cloud microservices (e.g., PC/FCI or intervention-based fault isolation). Not adapted to quantum noise channels, unitary equivalence gating, and mitigation-cost trade-offs.

## 3. Proposed Technical Mechanism (CCQRE)
The **Counterfactual Causal Quantum Repair Engine (CCQRE)** implements a closed-loop architecture comprising:
- **Implemented Today**:
  1. Controlled paired-seed `do(...)` noise-channel and circuit-structure ablation engine isolating causal attribution fractions with 95% confidence intervals;
  2. Strict separation between observational correlation graphs and interventional DAG edge states;
  3. Unitary-equivalence-gated multi-objective candidate synthesis combining structural Cirq passes with Mitiq ZNE and tensored readout inversion;
  4. Independent multi-seed + unseen held-out noise verification agent with explicit veto/disagreement logging.
- **Proposed Future Research Extensions (Not Yet Implemented)**:
  1. Subcircuit-localized counterfactual interventions targeting individual two-qubit entangling blocks via partial process tomography;
  2. Adaptive active-learning experiment scheduling that selects the next `do(...)` intervention minimizing causal graph entropy;
  3. Hardware-backend calibration drift integration against live QPU noise snapshots.

## 4. Potential Distinguishing Technical Features (Requiring Formal Prior-Art Search)
1. **Joint Structural-and-Mitigation Counterfactual Attribution**: Using paired-seed `do(...)` interventions across both noise parameters and circuit transformations to decide *whether* structural compression, readout inversion, ZNE folding, or both are causally warranted before incurring mitigation shot overhead.
2. **Adversarial Verifier Separation with Held-Out Noise Generalization**: Preventing compiler self-approval by requiring candidates proposed by an optimization agent to pass exact `complex128` process-fidelity checks *and* statistically significant improvement under an unseen out-of-distribution noise channel.

## 5. Experimental Evidence Requirement
All claims in downstream publications or filings must reference actual executed outputs persisted in `experiments/benchmark_results/` and SQLite experiment bundles, reporting exact effect sizes, confidence intervals, shot overhead, and negative/null results honestly.
