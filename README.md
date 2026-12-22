# Q-TRACE

**Counterfactual Causal Intelligence Framework for Autonomous Quantum Circuit Failure Diagnosis, Adaptive Optimization and Resilience Verification**

> *"Never Trust a Quantum Result. Diagnose. Intervene. Verify."*

Q-TRACE is a local, 100% open-source, offline-capable quantum circuit reliability and autonomous repair research platform. Instead of relying on correlation alone or trusting unverified compiler passes, Q-TRACE runs controlled `do(X = x')` interventions, executes paired-seed counterfactual experiments, proposes equivalence-screened multi-objective circuit repairs + error mitigation protocols, and subjects every candidate to independent statistical and held-out noise verification.

---

## Key Features

- **Counterfactual Causal Quantum Repair Engine (CCQRE)**
  - Structured circuit inspection (qubits, unitary depth, gate dependencies, entanglement interaction graph, redundancy detection).
  - Six physical quantum noise channels (`bit_flip`, `phase_flip`, `depolarizing`, `amplitude_damping`, `phase_damping`, `measurement`) plus `composite` NISQ profiles.
  - Rigorous distribution metrics (`TV`, `Hellinger`, `Classical Fidelity`, `Success Probability`, out-of-support error rate).
  - NetworkX Causal Dependency DAG separating **structural hypotheses**, **observational correlations**, and **controlled `do(...)` intervention ATEs** with 95% CIs & $p$-values.
  - Interactive Counterfactual Explorer comparing predicted vs. executed alternative worlds side by side.
  - Equivalence-gated multi-objective circuit repair (`gate_cancellation`, `single_qubit_fusion`, `commutation_simplification`, `noise_aware_compilation`) plus Readout Error Mitigation & Mitiq Zero-Noise Extrapolation (ZNE).
  - Independent verification auditing exact `complex128` process fidelity ($F_{\text{proc}} > 1 - 10^{-8}$), multi-seed paired $t$/Wilcoxon tests, and unseen held-out noise generalization.
- **10-Agent Deterministic Multi-Agent Architecture**
  - Separated responsibilities across 10 deterministic programmatic agents (`QuantumCircuitAnalyst`, `NoiseIntelligence`, `QuantumSimulation`, `FailureDetection`, `CausalIntelligence`, `CounterfactualExperiment`, `CircuitOptimization`, `ErrorMitigation`, `ScientificVerification`, `ResearchIntelligence`).
  - Strict separation of powers: optimization cannot self-approve; Agent 9 logs formal disagreements when rejecting or downgrading Agent 7 proposals.
- **Dark Scientific Streamlit Dashboard (10 Views)**
  - Overview, Quantum Laboratory, Noise Observatory, Causal Intelligence, Counterfactual Explorer, Autonomous Repair, Scientific Verification, Experiment History, Research Reports (ReportLab PDF), and Settings.

---

## Installation

### Prerequisites
- Python **3.10+** (verified on Python `3.10.11`)
- No paid API keys, no internet dependency at runtime, no external quantum hardware required.

### Setup
```bash
# 1. Clone or enter the Q-TRACE directory
cd Q-TRACE

# 2. Install pinned open-source dependencies
python -m pip install -r requirements.txt
```

> **Note on Windows Application Control (WDAC) Environments**: If `pip.exe` is restricted by policy, invoke `python -m pip` as shown above. Q-TRACE uses `cirq-core==1.4.1`, `pennylane==0.41.1`, `mitiq==0.46.0` (with `autoray==0.7.2`), `networkx==3.4.2`, `scipy==1.15.2`, `streamlit==1.38.0`, `SQLAlchemy==2.0.36`, and `reportlab==4.5.0`, avoiding unsigned Rust/Cython extensions blocked by strict WDAC policies.

---

## Usage

### Launch the Streamlit Research Laboratory
```bash
python -m streamlit run app.py
```

### Launch the REST API Server (Flask)
```bash
python -m api.server
# Health: GET http://localhost:8000/health
# Run CCQRE: POST http://localhost:8000/api/v1/run-ccqre
```

### Headless CLI Automation
```bash
python qtrace_cli.py doctor
python qtrace_cli.py run --algorithm bell_state --redundant --pdf
python qtrace_cli.py benchmark --extended
```

### Docker / Linux Cloud Deployment (Includes Full Qiskit + Aer Support)
```bash
docker compose up --build
```
Set `QTRACE_DATABASE_URL=postgresql+psycopg2://...` to switch from SQLite to PostgreSQL seamlessly.

### Run the Reproducible Benchmark Suite
```bash
python -m experiments.benchmark_suite
```
Outputs raw CSV/JSON results and comparative figures to `experiments/benchmark_results/`.

### Run Full Unit & End-to-End Integration Tests
```bash
python -m pytest -v
```

---

## Project Structure

```
Q-TRACE/
├── app.py                          # Dark scientific Streamlit entry point (10 views)
├── requirements.txt                # Pinned dependencies
├── DEVELOPMENT_STATUS.md           # Phase, module, and test status tracker
├── config/                         # Settings, resource bounds, dataclasses
├── core/                           # Circuit builder/QASM parser, analyzer, Cirq+PennyLane simulator, noise, metrics
├── intelligence/                   # Causal DAG, do-interventions, counterfactuals, multi-objective repair, hypotheses
├── mitigation/                     # Tensored readout calibration/inversion + Mitiq ZNE
├── verification/                   # Complex128 unitary/statevector equivalence + paired stats + held-out tests
├── agents/                         # 10 deterministic agents + shared state + orchestrator
├── database/                       # SQLite + SQLAlchemy repository
├── visualization/                  # Dark-theme Plotly & Matplotlib plots
├── reports/                        # ReportLab PDF scientific report generator
├── dashboard/                      # 10 Streamlit module views
├── experiments/                    # Reproducible benchmark suite & raw outputs
├── tests/                          # Unit & end-to-end integration tests
└── docs/                           # Architecture, math, methodology, experiments, limitations, patent research
```

---

## Documentation
- [Architecture & Roadmap](docs/architecture.md)
- [Mathematical Foundation](docs/mathematical_foundation.md)
- [Research Methodology](docs/methodology.md)
- [Experimental Benchmarks](docs/experiments.md)
- [Known Limitations](docs/limitations.md)
- [Research & Prior-Art Notes](docs/patent_research.md)
