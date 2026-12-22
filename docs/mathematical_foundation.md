# Q-TRACE Mathematical Foundation

## 1. Probability Distribution Divergence & Failure Metrics

Let $P$ denote the ideal noiseless computational-basis probability distribution over bitstrings $x \in \{0,1\}^m$ and $Q$ denote the noisy (or mitigated) empirical distribution obtained from $S$ measurement shots.

### 1.1 Total Variation Distance (TV)
$$\text{TV}(P, Q) = \frac{1}{2} \sum_{x \in \{0,1\}^m} |P(x) - Q(x)| \in [0, 1]$$
- **Operational meaning**: Maximum absolute difference in probability assigned to any computational event $A \subseteq \{0,1\}^m$, i.e. $\sup_A |P(A) - Q(A)|$.
- **Limitation**: Evaluates only diagonal elements (populations) in the $Z$ measurement basis; pure phase errors occurring immediately before $Z$-basis measurement do not change computational populations unless preceded by interfering unitaries.

### 1.2 Hellinger Distance
$$H(P, Q) = \frac{1}{\sqrt{2}} \sqrt{\sum_{x \in \{0,1\}^m} \left(\sqrt{P(x)} - \sqrt{Q(x)}\right)^2} \in [0, 1]$$
- **Relationship to Bhattacharyya coefficient**: $H(P, Q)^2 = 1 - \sum_x \sqrt{P(x)Q(x)}$.
- **Limitation**: Finite-shot zero-count bins can inflate $H(P, Q)$ slightly when support size $2^m$ is large relative to $S$.

### 1.3 Classical Fidelity
$$F_{\text{cl}}(P, Q) = \left(\sum_{x \in \{0,1\}^m} \sqrt{P(x) Q(x)}\right)^2 = \left(1 - H(P, Q)^2\right)^2 \in [0, 1]$$
- **Limitation**: Upper-bounds quantum state fidelity $F(\rho, \sigma) = (\text{Tr}\sqrt{\sqrt{\rho}\sigma\sqrt{\rho}})^2$ and cannot detect relative-phase decoherence without rotated-basis measurements.

### 1.4 Algorithmic Success Probability
Given valid output predicate $\mathcal{V}: \{0,1\}^m \to \{0,1\}$ (or expected support $\mathcal{S} \subseteq \{0,1\}^m$):
$$P_{\text{succ}}(Q) = \sum_{x: \mathcal{V}(x)=1} Q(x)$$

---

## 2. Controlled Causal Intervention Effect ($\widehat{\text{ATE}}$)

Observational correlation $\text{Corr}(X_i, Y)$ across logged experiments is confounded by circuit topology, depth $D(C)$, and gate count $G(C)$. Q-TRACE estimates causal attribution via controlled paired-seed interventions $do(X_i = x')$:

$$\widehat{\text{ATE}}(X_i: x_0 \to x') = \frac{1}{K} \sum_{k=1}^{K} \left[ Y\big(do(X_i = x'), s_k\big) - Y\big(do(X_i = x_0), s_k\big) \right]$$

where $Y$ is typically $\text{TV}(P_{\text{ideal}}, P_{\text{noisy}})$ and $s_1, \dots, s_K$ are paired simulator random seeds holding circuit $C$, shot count $S$, and all non-intervened factors $X_{-i}$ fixed.

Uncertainty is reported via paired sample standard error $\text{SE} = s_d / \sqrt{K}$, two-sided $95\%$ Student-$t$ interval $\widehat{\text{ATE}} \pm t_{0.975, K-1} \cdot \text{SE}$, and paired $t$-test / Wilcoxon signed-rank $p$-values.

For factor ablation ($do(X_i = 0)$), the attribution fraction is:
$$A(X_i) = \max\!\left(0, \frac{\bar{Y}_{\text{baseline}} - \bar{Y}_{do(X_i=0)}}{\bar{Y}_{\text{baseline}}}\right)$$

---

## 3. Exact Equivalence Criterion

Before any candidate circuit $C'$ is ranked or accepted, its measurement-stripped unitary $U(C') \in U(2^n)$ is compared against $U(C)$ via global-phase-invariant Hilbert-Schmidt process fidelity:

$$F_{\text{proc}}(U, U') = \frac{\left|\text{Tr}(U^\dagger U')\right|^2}{2^{2n}}$$

Equivalence requires:
$$1 - F_{\text{proc}}(U, U') \le \epsilon, \quad 1 - |\langle \psi_0(C) | \psi_0(C') \rangle|^2 \le \epsilon, \quad 1 - |\langle \psi_+(C) | \psi_+(C') \rangle|^2 \le \epsilon$$
with $\epsilon = 10^{-8}$ evaluated in `complex128` double precision.

---

## 4. Normalized Multi-Objective Optimization Function

Candidate repairs are ranked by minimizing:

$$J(C') = \tilde{\alpha} L(C') + \tilde{\beta} \frac{D(C')}{D(C_0)} + \tilde{\gamma} \frac{G(C')}{G(C_0)} + \tilde{\delta} R(C') + \tilde{\varepsilon} \frac{E(C')}{4}$$

where:
- $L(C') = \text{TV}(P_{\text{ideal}}, P_{\text{noisy}}(C')) \in [0, 1]$ is output distribution loss,
- $D(C') / D(C_0)$ is normalized circuit depth relative to baseline $C_0$,
- $G(C') / G(C_0)$ is normalized gate count relative to baseline $C_0$,
- $R(C') = |\text{TV}(1.5\theta) - \text{TV}(0.5\theta)| \in [0, 1]$ is local noise sensitivity,
- $E(C')$ is execution shot cost ratio (1.0 for unmitigated circuits, $>1.0$ when calibration or ZNE folding shots are incurred),
- $(\tilde{\alpha}, \tilde{\beta}, \tilde{\gamma}, \tilde{\delta}, \tilde{\varepsilon})$ are user-configurable weights normalized to sum to $1$.

Because every term represents a cost or degradation quantity, **strictly lower $J(C')$ denotes superior multi-objective performance** without silently sacrificing equivalence or inflating unmeasured costs.
