# Proof note — a joint √n limit for (θ_j, ψ_j) on a frozen partition with a shared pool/gold sample

Scope: the fixed-partition target of task T2.1 in the project description. This is a **standard argument** (delta method + multivariate CLT, as in PPI/PPI++), stated for the paired same-pool design; the overlap covariance is the part the project description needs explicitly. Numerical check of the variance formulas: T4 check of the sealed evaluation (`sealed_eval/eval_results.json`, sha256 ee15e73a…), A 36/36, B 30/30.

## 1. Setting

- Items $(X, Y, \tilde Y)$ i.i.d. from $P$; $Y$ gold label, $\tilde Y$ annotator label, both with finite second moments (binary in the pilot and harness).
- **Partition.** A partition $\mathcal C=\lbrace 1,\dots,C\rbrace$ of the feature space and the explanation game are fixed on a proxy split drawn independently of the pool. Write $C(X)$ for the cell, $p_c=P(C(X)=c)$, $\mu_c=E[Y\mid C=c]$, $m_c=E[\tilde Y\mid C=c]$. Game weights $b_{jc}$ are fixed (A2). All statements below are conditional on the partition and $b$; independence of the proxy split makes this conditioning harmless.
- **Targets.** $\theta_j=\sum_c b_{jc}\mu_c$, $\tilde\varphi_j=\sum_c b_{jc} m_c$, $\psi_j=\tilde\varphi_j-\theta_j$.
- **Design.** Pool $\mathcal P$ of size $N$ with $\tilde Y$ observed; gold subset $G\subset\mathcal P$ of size $n$ drawn by simple random sampling without replacement from the pool, with $Y$ observed on $G$. Asymptotics: $n\to\infty$, $n/N\to\rho\in[0,1]$.
- **Support.** $p_c>0$ for every $c$ in the fixed support set $S_j=\lbrace c:b_{jc}\neq0\rbrace$. All sums for feature $j$ use $S_j$. The estimators may be extended arbitrarily off the support event, which has probability tending to one.
- **Estimators.** Cell means $\hat\mu_c^G$, $\hat m_c^G$ (gold) and $\hat m_c^{\mathcal P}$ (pool), defined when the cell count is positive;
  $\hat\theta_j=\sum_c b_{jc}\lbrace \hat\mu_c^G+\hat\lambda_j(\hat m_c^{\mathcal P}-\hat m_c^G)\rbrace$, $\hat\psi_j=\sum_c b_{jc}\hat m_c^{\mathcal P}-\hat\theta_j$,
  with $\hat\lambda_j\to_p\lambda_j\in\mathbb R$. The harness clips $\hat c_{YT}/\max\lbrace (1+n/N)\hat v_T,10^{-12}\rbrace$ to $[0,1]$; the proposition assumes consistency of the tuning sequence, not optimality.

## 2. Result

**Proposition 2.** Under the setting above, for a fixed feature $j$ with support set $S_j$ and $\rho\in[0,1]$ (no simultaneous statement over features is made; see §5 Selection),

$$\sqrt n\begin{pmatrix}\hat\theta_j-\theta_j\cr  \hat\psi_j-\psi_j\end{pmatrix}\ \Rightarrow\ N\left(0,\ \begin{pmatrix}V_\theta & V_{\theta\psi}\cr  V_{\theta\psi} & V_\psi\end{pmatrix}\right),$$

with, writing $a_Y=b_{jC}(Y-\mu_C)/p_C$, $a_T=b_{jC}(\tilde Y-m_C)/p_C$, $u=a_Y-\lambda_j a_T$, $v_u=\mathrm{Var}(u)$, $v_P=\mathrm{Var}(a_T)$, $c_{uT}=\mathrm{Cov}(u,a_T)$:
- $V_\theta=v_u+\rho (\lambda_j^2 v_P+2\lambda_j c_{uT})$
- $V_\psi=v_u+\rho \lbrace (1-\lambda_j)^2 v_P-2(1-\lambda_j)c_{uT}\rbrace$
- $V_{\theta\psi}=-v_u+\rho \lbrace \lambda_j(1-\lambda_j)v_P+(1-2\lambda_j)c_{uT}\rbrace$.

Equivalently, at sample sizes $(n,N)$ and writing $\lambda$ for $\lambda_j$: $\mathrm{Var}(\hat\theta_j)\approx v_u/n+\lambda^2v_P/N+2\lambda c_{uT}/N$, $\mathrm{Var}(\hat\psi_j)\approx v_u/n+(1-\lambda)^2v_P/N-2(1-\lambda)c_{uT}/N$, $\mathrm{Cov}\approx -v_u/n+\lambda(1-\lambda)v_P/N+(1-2\lambda)c_{uT}/N$. These are the leading linearized-score formulas. The sealed harness estimates the corresponding variances and covariance using the realized-count form in §4. The terms in $c_{uT}/N$ are the overlap terms: they vanish when gold and pool are disjoint samples and are what the shared-gold design adds. A usual normal marginal interval for $\theta_j$ requires $V_\theta>0$ and a consistent estimator of this scaled variance (§4). Since $\det V=\rho (v_uv_P-\rho c_{uT}^2)\ge\rho(1-\rho)v_uv_P$ (Cauchy–Schwarz), $V$ is positive definite when $0<\rho<1$ and $v_u,v_P>0$; under this condition a joint Wald region for $(\theta_j,\psi_j)$ follows with consistent variance estimates. At $\rho=0$ the pair is degenerate ($\hat\psi_j\approx$ const $-\hat\theta_j$) and only the marginal interval for $\theta_j$ is considered, subject to its positive-variance condition. The main H2 cells use $n/N\in\lbrace 0.05,0.10,0.20\rbrace$; T4 uses $n/N\in\lbrace 0.10,0.20\rbrace$.

## 3. Proof

**Step 1 (linearization of cell means).** For a sample $S$ of size $k$ drawn i.i.d. from $P$, $\hat\mu^S_c=\sum_{i\in S}1\lbrace C_i=c\rbrace Y_i/\sum_{i\in S}1\lbrace C_i=c\rbrace$. Since $k^{-1}\sum 1\lbrace C_i=c\rbrace \to_p p_c>0$, the delta method for a ratio gives
$\hat\mu^S_c-\mu_c=k^{-1}\sum_{i\in S}1\lbrace C_i=c\rbrace (Y_i-\mu_c)/p_c+o_p(k^{-1/2})$, and the same for $\tilde Y$. Summing with the fixed weights $b_{jc}$:
$\sum_c b_{jc}(\hat\mu^S_c-\mu_c)=\bar a_Y^S+o_p(k^{-1/2})$, $\sum_c b_{jc}(\hat m^S_c-m_c)=\bar a_T^S+o_p(k^{-1/2})$, where $\bar a^S$ is the sample mean over $S$. Cells with $b_{jc}=0$ do not enter; for cells in $S_j$ each gold count diverges in probability, so the fixed support rule (gold count $\ge 5$ in every cell of $S_j$) holds with probability $\to1$ and does not affect the limit.

**Step 2 (shared sample).** Because $\mathcal P$ is i.i.d. and $G$ is a simple random subsample chosen independently of the data, $G$ and $R=\mathcal P\setminus G$ are independent i.i.d. samples of sizes $n$ and $N-n$. Write $\rho_n=n/N$. Then $\sqrt n \bar a_T^{\mathcal P}=\rho_n\sqrt n \bar a_T^G + D_n$ with $D_n=(\sqrt n/N)\sum_{i\in R}a_{T,i}$, where an empty sum is zero.

**Step 3 (expansion).** By Steps 1–2,
$\hat\theta_j-\theta_j=\bar u^G+\hat\lambda_j \bar a_T^{\mathcal P}+o_p(n^{-1/2})$ and $\hat\psi_j-\psi_j=(1-\hat\lambda_j)\bar a_T^{\mathcal P}-\bar u^G+o_p(n^{-1/2})$, where $\bar u^G=\bar a_Y^G-\hat\lambda_j\bar a_T^G$.
Since $\bar a_T^{\mathcal P}$ and $\bar a_T^G$ are $O_p(n^{-1/2})$ and $\hat\lambda_j-\lambda_j=o_p(1)$, replacing $\hat\lambda_j$ by $\lambda_j$ changes both expansions by $o_p(n^{-1/2})$ (the $\lambda$ coefficient multiplies $\sum_c b_{jc}(\hat m_c^{\mathcal P}-\hat m^G_c)=O_p{(n^{-1/2})}$).

**Step 4 (CLT).** The multivariate i.i.d. CLT applies to the gold block. With $r=N-n$, $D_n$ is independent of that block and has variance $nrv_P/N^2=\rho_n(1-\rho_n)v_P$. For $0<\rho<1$, $r\to\infty$ and the scalar CLT for $r^{-1/2}\sum_R a_{T,i}$ gives $D_n\Rightarrow N(0,\rho(1-\rho)v_P)$. For $\rho=0$ or $1$, $D_n\to0$ in $L^2$. With fixed $u=a_Y-\lambda a_T$ the overlap gives $\mathrm{Cov}(\bar u^G,\bar a_T^{\mathcal P})=c_{uT}/N$ and $\mathrm{Var}(\bar a_T^{\mathcal P})=v_P/N$. Cramér–Wold and Slutsky give the stated joint limit (which can be singular). □

## 4. Variance estimation

- **Plug-in (expected-count) estimator.** Replace $p_c$, $\mu_c$, $m_c$, $\lambda_j$ and the moments by sample analogues; consistency follows from the law of large numbers and the continuous mapping theorem.
- **Post-stratified estimator (used in the sealed evaluation; development-stage amendment N1, fixed before the seal).** Use the realized cell counts $n_c$ (gold) and $N_c$ (pool), within-cell sample (co)variances $s^2_{YY,c},s^2_{TT,c},s_{YT,c}$ (gold) and $\tau^2_c$ (pool), and the fitted tuning value $\hat\lambda_j$, written $\lambda$ in the estimator formulas of this item.
  $\widehat{\mathrm{Var}}(\hat\theta_j)=\sum_c b_{jc}^2\lbrace s^2_{u,c}/n_c+\lambda^2\tau^2_c/N_c+2\lambda s_{uT,c}/N_c\rbrace$, $s^2_u=s^2_{YY}-2\lambda s_{YT}+\lambda^2 s^2_{TT}$, $s_{uT}=s_{YT}-\lambda s^2_{TT}$, and analogously for ψ and the covariance. Because $E[u\mid C]=E[a_T\mid C]=0$, the limits decompose by cell: $v_u=\sum_c b_{jc}^2\sigma^2_{u,c}/p_c$, $v_P=\sum_c b_{jc}^2\sigma^2_{T,c}/p_c$, $c_{uT}=\sum_c b_{jc}^2\sigma_{uT,c}/p_c$, with $\sigma^2_{u,c},\sigma^2_{T,c},\sigma_{uT,c}$ the within-cell (co)variances. On $S_j$, $n/n_c\to_p 1/p_c$ and $n/N_c\to_p\rho/p_c$, and the within-cell sample (co)variances are consistent, so $n\cdot\widehat{\mathrm{Var}}(\hat\theta_j)\to_p V_\theta$, and likewise for ψ and the covariance. Proposition 2 is therefore unchanged (Holt & Smith 1979 for the conditional rationale). This estimator uses realized counts in the within-cell variance and overlap terms instead of replacing them by expected counts. This addresses one possible source of sparse-cell discrepancies in the leading approximation; sample tuning and conditioning on support can also matter. In the sealed evaluation the largest observed absolute relative marginal-variance errors were 2.76\% for $\theta$ and 3.07\% for $\psi$ (both A x5, $n=1{,}600$). There were 27 negative errors among 44 checks. These simulation results do not establish a finite-sample bias bound.
- **Cross term in the post-stratified form.** At fixed $\lambda$, conditional on the counts, the gold residual score and pooled proxy score in cell $c$ overlap on $n_c$ items. The within-cell covariance of their averages is therefore $\sigma_{uT,c}/N_c$. Here the cell scores omit the factors $b_{jc}/p_c$; averaging their squared-weighted contributions and using the count limits above gives the same leading overlap term as the influence-function calculation. This conditions on counts, not on realized pool outcomes.

## 5. What the result does not cover (stated in the project description)

- **Selection.** Proposition 2 gives a pointwise joint limit for a fixed $j$. The usual marginal interval requires positive limiting marginal variance; the ordinary joint Wald region uses the full-rank condition in §2. Coverage after sign declaration (only features whose interval excludes zero) is a selective-inference statement; the H2 gate judges it with the BY-style reporting interval, and results of the sealed evaluation are empirical (eval_PREREG §1.1, §1.2).
- **Small cells.** The limit assumes fixed positive $p_c$. Near-threshold cell sizes are a finite-sample regime. In the sealed evaluation, 20 of the 40 exact-null false declarations in Family B merge at $n=400$ coincided with a supported cell with zero estimated gold variance. This is a descriptive count; the run did not identify its causal contribution to the H2 failure.
- **Tuning.** The clipped harness choice is given in §1. Proposition 2 uses a consistent tuning sequence and does not establish finite-sample optimality.
- **Adaptive partitions, nonlinear learners, cross-fitting.** Not covered; the project description schedules adaptive trees and neural targets after the H2 gate.
