# Off-policy coefficients under override rules

This note supports the "Override rules" paragraph of T2.3 in the proposal. It concerns population least-squares coefficients. The numerical checks are in `override_check.py` and `override_check_output.txt`.

## Setting
- The learner is the population least-squares fit of a label on $(1,x)$, with $x=(x_S,x_{-S})$, finite second moments, and $\mathrm{Var}(x)\succ0$. Write $m(x)=E[y\mid x]$ for the gold label $y\in\lbrace 0,1\rbrace$.
- The annotator first flips $y$ with probability $q\in[0,1/2)$. A rule then replaces the label by $c(x_S)$ with probability $a(x_S)\in[0,1]$. Both randomizations are independent of $y$ given $x$. With $w=1-a$,
$$E[\tilde y\mid x]=w(x_S)\lbrace q+(1-2q) m(x)\rbrace +a(x_S) c(x_S).$$
- Let $V(x_S)=\mathrm{Var}(x_{-S}\mid x_S)$ and $C(x_S)=\mathrm{Cov}(x_{-S},m(x)\mid x_S)=\mathrm{Cov}(x_{-S},y\mid x_S)$. Let $L(x_S)$ be the linear projection of $x_{-S}$ on $(1,x_S)$, $\delta(x_S)=E[x_{-S}\mid x_S]-L(x_S)$, and $\Omega=E[V]+E[\delta\delta^\top]$.
- $\theta$ and $\tilde\theta$ are the coefficients for gold and annotator labels.

## Theorem (exact decomposition)
$$\theta_{-S}=\Omega^{-1}\lbrace E[C]+E[\delta m_S]\rbrace,\qquad \tilde\theta_{-S}=\Omega^{-1}\lbrace (1-2q) E[w C]+E[\delta \tilde m_S]\rbrace,$$
where $m_S=E[y\mid x_S]$ and $\tilde m_S=E[\tilde y\mid x_S]$.

**Proof.** Let $R=x_{-S}-L(x_S)$. By the Frisch–Waugh theorem, the coefficient on $x_{-S}$ for a label $t$ is $E[RR^\top]^{-1}E[R t]$. Write $R=(x_{-S}-E[x_{-S}\mid x_S])+\delta$. The two terms are orthogonal, so $E[RR^\top]=\Omega$. Conditionally on $x_S$, the first term has mean zero, so it is orthogonal to every function of $x_S$. The part of $E[t\mid x]$ that varies with $x_{-S}$ is $m$ for gold labels and $(1-2q) w(x_S) m$ for annotator labels. The first term therefore contributes $E[C]$ and $(1-2q)E[wC]$. The second term contributes $E[\delta E[t\mid x_S]]$. ∎

## Corollary 1 (sign preservation)
Suppose $E[x_{-S}\mid x_S]$ is affine, so $\delta=0$, and let $g(x_S)=\Omega^{-1}C(x_S)$ with $\Omega=E[V]$. Then
$$\theta_j=E[g_j(x_S)],\qquad \tilde\theta_j=(1-2q) E[w(x_S) g_j(x_S)].$$
If $g_j(x_S)$ keeps one sign across $x_S$, then
$$(1-2q) \inf w\cdot|\theta_j|\le|\tilde\theta_j|\le(1-2q) \sup w\cdot|\theta_j|,$$
and $\tilde\theta_j$ has the sign of $\theta_j$ whenever $P(w g_j\ne0)>0$. If the rule overrides with certainty ($a=1$) wherever $g_j\ne0$, then $\tilde\theta_j=0$. If $g_j\equiv0$, both coefficients are zero.

## Corollary 2 (Gaussian features, increasing index model)
Let $x$ be Gaussian and $m(x)=G(\beta_0+x^\top\beta)$ with $G$ differentiable and increasing. Then $V$ is constant, $E[x_{-S}\mid x_S]$ is affine, and Stein's lemma gives $g(x_S)=E[G'(\beta_0+x^\top\beta)\mid x_S] \beta_{-S}$. The factor is nonnegative, so Corollary 1 applies to every $j\notin S$. If $\beta_{-S}\ne0$ and $P(a(x_S)<1)>0$, all off-policy coefficients shrink by the same positive factor
$$(1-2q) \frac{E[w G']}{E[G']}$$
and keep their signs. If $a=1$ almost surely, the factor is zero.

## Scope
- The result covers least-squares coefficients. For logistic refits the check script reports numerical ratios only.
- Word-occurrence features can have $\delta\ne0$. The term $E[\delta(\tilde m_S-m_S)]$ can then reverse a sign; the script includes such an example.
- If an interaction with $x_S$ changes the sign of $g_j$, an override can reverse the off-policy coefficient; the script includes such an example.
- The coefficients of the policy features $x_S$ carry no sign guarantee.
