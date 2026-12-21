#!/usr/bin/env python3
"""Panel 7 T3/T5 sealed evaluation harness for the fixed-partition target (synthetic only, no human data).

Extends the Panel 6 fixture (prior_panels/panel6_fixture/fixture.py) along the axes fixed in eval_PREREG.md:
  families   A (= Panel 6 fixture DGP) and B (second low-dimensional family, policy reversal of opposite sign)
  splits     fine (depth-5 proxy tree, minleaf 60) and merge (deterministic nested pruning of the fine tree)
  arms       proxy_only, gold_only, ppi_marginal (variance ablation: same theta, overlap covariance omitted), ours (joint + selective)
  intervals  unadjusted 95% and a BY-style reporting interval (Benjamini-Yekutieli 2005 form) on the same declared set
Modes (--mode):
  --regress      family A, fine split, no dof correction, DEV seed: must reproduce leader_checks/fixture_results_dc.json
  dev            DEV seed 20261219 (already seen), all regimes -> dev_results.json
  lock-planner   DEV planner lock (seed DEV+1) -> planner_lock.json
  manifest       hashes of sealed files, external inputs (legacy reference, SST-2 smoke inputs), environment, fixed config -> MANIFEST.json
  eval           --manifest-digest <posted sha256> --commit-ext-claude-2 <c2> --commit-ext-codex <cc> required; MANIFEST recomputed and compared; SEED.json binds digest + two
                 verifier nonces (commit-reveal); writes eval_results.json once (temp file + no-clobber link)
  replay         same checks and seed, different output path; run metadata goes to <out>.run.json so result files compare byte-wise
"""
import argparse, hashlib, itertools, json, math, pathlib, sys
from statistics import NormalDist
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DEV_SEED = 20261219
N_POOL, N_SPLIT = 8000, 8000
BUDGETS = [100, 200, 400, 800, 1600]
MIN_SUPPORT = 5
MERGE_EXPECTED = 2 * MIN_SUPPORT        # merge sibling leaves whose expected gold count n*mass < 10
DELTA = 0.02                            # near-null: 0 < |theta| < DELTA (prespecified)
Z95, Z_JOINT = 1.959964, 2.241403
Q_FCR = 0.05
NB = NormalDist()

FAMILIES = {
    'A': dict(D=6, p_plus=[0.5, 0.5, 0.5, 0.5, 0.5, 0.08], policy=2,
              coef=dict(lin=[0.9, -0.7, 0.3, 0.06, 0.0, 0.8], inter=[(0, 2, 0.5)]),
              proxy=dict(pos=(0.05, 0.35), neg=(0.05, 0.90))),   # p(yt=1|y,x_policy) = a + b*y
    'B': dict(D=5, p_plus=[0.5, 0.4, 0.5, 0.5, 0.10], policy=1,
              coef=dict(lin=[0.8, -0.45, 0.04, 0.0, -0.9], inter=[(0, 2, 0.4)]),
              proxy=dict(pos=(0.45, 0.50), neg=(0.02, 0.95))),
}


class Model:
    def __init__(self, fam, seed, split_mode, n_plan, dof):
        f = FAMILIES[fam]; self.fam = fam; self.D = D = f['D']; self.policy = f['policy']
        self.f = f; self.dof = dof
        self.pts = np.array(list(itertools.product([-1, 1], repeat=D)), dtype=float)
        self.P_X = self.px(np.array(f['p_plus']))
        self.rng = np.random.default_rng(seed)
        s_idx, _, s_yt = self.draw(N_SPLIT)
        self.tree = self.grow(s_idx, s_yt)
        self.split_mass = np.bincount(s_idx, minlength=len(self.pts)) / N_SPLIT
        tree = self.tree if split_mode == 'fine' else self.prune(self.tree, n_plan)
        self.leaves = self.leaves_of(tree)
        allp = sorted(p for L in self.leaves for p in L)
        assert allp == list(range(len(self.pts))), 'partition must cover every point exactly once'
        for F in self.leaves_of(self.tree):                     # nested: each fine leaf inside one coarse leaf
            assert sum(set(F) <= set(L) for L in self.leaves) == 1, 'fine leaf without a unique coarse parent'
        self.leaf_of = np.empty(len(self.pts), int)
        for c, L in enumerate(self.leaves):
            self.leaf_of[L] = c
        self.C = len(self.leaves)
        ref = np.array([np.mean(self.pts[s_idx, j] > 0) for j in range(D)])
        self.ref, self.outer = ref, self.px(ref)
        self.A = self.shap_matrix()
        self.B = self.cell_weights(self.leaf_of, self.C)
        self.theta, self.psi = self.truth(self.leaf_of, self.C, self.B)
        self.cls = []
        for j in range(D):
            t = abs(self.theta[j])
            self.cls.append('null' if t < 1e-12 else ('policy' if j == self.policy else ('near-null' if t < DELTA else 'signal')))
        # resolution reference: truth on the fine partition (identical for split_mode == 'fine')
        fl = self.leaves_of(self.tree); lf = np.empty(len(self.pts), int)
        for c, L in enumerate(fl):
            lf[L] = c
        self.theta_fine, _ = self.truth(lf, len(fl), self.cell_weights(lf, len(fl)))

    # ---- DGP ----
    def px(self, pp):
        return np.prod(np.where(self.pts > 0, pp, 1 - pp), axis=1)

    def p_gold(self, x):
        c = self.f['coef']; l = sum(b * x[:, j] for j, b in enumerate(c['lin']))
        for i, k, b in c['inter']:
            l = l + b * x[:, i] * x[:, k]
        return 1 / (1 + np.exp(-l))

    def p_proxy_given(self, y, xp):
        (ap, bp), (an, bn) = self.f['proxy']['pos'], self.f['proxy']['neg']
        return np.where(xp > 0, ap + bp * y, an + bn * y)

    def p_proxy(self, x):
        pg = self.p_gold(x); xp = x[:, self.policy]
        return pg * self.p_proxy_given(1, xp) + (1 - pg) * self.p_proxy_given(0, xp)

    def draw(self, n):
        idx = self.rng.choice(len(self.pts), size=n, p=self.P_X)
        x = self.pts[idx]
        y = (self.rng.random(n) < self.p_gold(x)).astype(float)
        yt = (self.rng.random(n) < self.p_proxy_given(y, x[:, self.policy])).astype(float)
        return idx, y, yt

    # ---- partition ----
    def grow(self, idx, yt, maxdepth=5, minleaf=60):
        pts, D = self.pts, self.D
        def rec(pids, rows, d, used):
            if d == maxdepth:
                return pids
            best = None; base = yt[rows].var() * len(rows)
            for j in range(D):
                if j in used:
                    continue
                l = rows[pts[idx[rows], j] < 0]; r = rows[pts[idx[rows], j] > 0]
                if len(l) < minleaf or len(r) < minleaf:
                    continue
                gain = base - yt[l].var() * len(l) - yt[r].var() * len(r)
                if best is None or gain > best[0]:
                    best = (gain, j, l, r)
            if best is None or best[0] <= 0:
                return pids
            _, j, l, r = best
            return (rec([p for p in pids if pts[p, j] < 0], l, d + 1, used | {j}),
                    rec([p for p in pids if pts[p, j] > 0], r, d + 1, used | {j}))
        return rec(list(range(len(pts))), np.arange(len(idx)), 0, frozenset())

    def leaves_of(self, t):
        return [t] if isinstance(t, list) else self.leaves_of(t[0]) + self.leaves_of(t[1])

    def prune(self, t, n_plan):
        """Deterministic nested pruning, bottom-up: a node whose direct child is a leaf with expected gold
        count n_plan * (proxy-split mass) below MERGE_EXPECTED is collapsed into one leaf (its split and
        every split below it are removed). Uses only the proxy split, never gold labels."""
        if isinstance(t, list):
            return t
        l, r = self.prune(t[0], n_plan), self.prune(t[1], n_plan)
        small = [isinstance(c, list) and self.split_mass[c].sum() * n_plan < MERGE_EXPECTED for c in (l, r)]
        if any(small):                     # remove this split: the node becomes one leaf
            return sorted(p for c in (l, r) for L in self.leaves_of(c) for p in L)
        return (l, r)

    # ---- explanation game ----
    def shap_matrix(self):
        pts, D = self.pts, self.D; K = len(pts)
        A = np.zeros((D, K)); R = np.where(pts > 0, self.ref, 1 - self.ref)
        for xi in range(K):
            x = pts[xi]; cache = {}
            for S in itertools.chain.from_iterable(itertools.combinations(range(D), r) for r in range(D + 1)):
                m = np.ones(K)
                for k in range(D):
                    m = m * ((pts[:, k] == x[k]) if k in S else R[:, k])
                cache[frozenset(S)] = m
            for j in range(D):
                others = [k for k in range(D) if k != j]; phi = np.zeros(K)
                for r in range(D):
                    coef = math.factorial(r) * math.factorial(D - r - 1) / math.factorial(D)
                    for S in itertools.combinations(others, r):
                        phi += coef * (cache[frozenset(S) | {j}] - cache[frozenset(S)])
                A[j] += self.outer[xi] * np.sign(x[j]) * phi
        return A

    def cell_weights(self, leaf_of, C):
        B = np.stack([self.A[:, leaf_of == c].sum(axis=1) for c in range(C)], axis=1)
        B[np.abs(B) < 1e-12] = 0.0
        return B

    def truth(self, leaf_of, C, B):
        pc = np.array([self.P_X[leaf_of == c].sum() for c in range(C)])
        mu = np.array([(self.P_X * self.p_gold(self.pts))[leaf_of == c].sum() for c in range(C)]) / pc
        mut = np.array([(self.P_X * self.p_proxy(self.pts))[leaf_of == c].sum() for c in range(C)]) / pc
        th = B @ mu
        return th, B @ mut - th

    # ---- one replicate ----
    def replicate(self, budgets):
        B, C, D = self.B, self.C, self.D
        idx, y, yt = self.draw(N_POOL)
        cell = self.leaf_of[idx]
        pc = np.bincount(cell, minlength=C) / N_POOL
        mut = np.bincount(cell, weights=yt, minlength=C) / np.maximum(np.bincount(cell, minlength=C), 1)
        a = B[:, cell] / np.maximum(pc[cell], 1e-12) * (yt - mut[cell])
        out = {'proxy_only': dict(est=B @ mut, se=a.std(axis=1, ddof=1) / math.sqrt(N_POOL), unsup=np.zeros(D, bool))}
        rows = {}
        for n in budgets:
            g = self.rng.choice(N_POOL, size=n, replace=False)
            gc = cell[g]; cnt = np.bincount(gc, minlength=C)
            muG = np.bincount(gc, weights=y[g], minlength=C) / np.maximum(cnt, 1)
            mutG = np.bincount(gc, weights=yt[g], minlength=C) / np.maximum(cnt, 1)
            unsup = np.array([np.any((B[j] != 0) & (cnt < MIN_SUPPORT)) for j in range(D)])
            vcell = np.bincount(gc, weights=y[g] ** 2, minlength=C) / np.maximum(cnt, 1) - muG ** 2
            zv = np.array([np.any((B[j] != 0) & (cnt >= MIN_SUPPORT) & (vcell <= 1e-12)) for j in range(D)])
            infl = 1.0                                      # legacy path (--regress) uses expected-count variance, no dof
            aY = B[:, gc] / pc[gc] * (y[g] - muG[gc]); aT = B[:, gc] / pc[gc] * (yt[g] - mutG[gc])
            r = {'gold_only': dict(est=B @ muG, se=np.sqrt(infl) * aY.std(axis=1, ddof=1) / math.sqrt(n), unsup=unsup, zv=zv)}
            vT = aT.var(axis=1, ddof=1); cYT = np.array([np.cov(aY[j], aT[j])[0, 1] for j in range(D)])
            lam = np.clip(cYT / np.maximum((1 + n / N_POOL) * vT, 1e-12), 0, 1)
            th = B @ muG + lam * (B @ mut - B @ mutG)
            u = aY - lam[:, None] * aT; vP = a.var(axis=1, ddof=1)
            cuv = np.array([np.cov(u[j], aT[j])[0, 1] for j in range(D)])
            vu = infl * u.var(axis=1, ddof=1)
            var_marg = vu / n + lam ** 2 * vP / N_POOL
            var_th = var_marg + 2 * lam * cuv / N_POOL
            var_ps = vu / n + (1 - lam) ** 2 * vP / N_POOL - 2 * (1 - lam) * cuv / N_POOL
            cov_tp = -vu / n + lam * (1 - lam) * vP / N_POOL + (1 - 2 * lam) * cuv / N_POOL
            if self.dof:
                # N1 A (PI 2026-12-20): post-stratified variance conditional on realized gold and pool cell counts
                # (Holt & Smith 1979). Supersedes the expected-count influence variance and the n/(n-C) factor.
                # The legacy (expected-count, no dof) path is kept only for --regress.
                Np = np.bincount(cell, minlength=C).astype(float)

                def cvar(v, w, cnts, lab):
                    m1 = np.bincount(lab, weights=v, minlength=C) / np.maximum(cnts, 1)
                    m2 = np.bincount(lab, weights=w, minlength=C) / np.maximum(cnts, 1)
                    s_ = np.bincount(lab, weights=v * w, minlength=C)
                    return (s_ - cnts * m1 * m2) / np.maximum(cnts - 1, 1)
                sYY = cvar(y[g], y[g], cnt, gc); sTT = cvar(yt[g], yt[g], cnt, gc); sYT = cvar(y[g], yt[g], cnt, gc)
                tau = cvar(yt, yt, Np, cell)
                B2 = B ** 2; ic = np.where(cnt > 1, 1 / np.maximum(cnt, 1), 0.0); ip = 1 / np.maximum(Np, 1)
                L = lam[:, None]
                su = sYY[None, :] - 2 * L * sYT[None, :] + L ** 2 * sTT[None, :]
                cu = sYT[None, :] - L * sTT[None, :]
                var_go = (B2 * sYY[None, :] * ic[None, :]).sum(axis=1)
                var_marg = (B2 * (su * ic[None, :] + L ** 2 * tau[None, :] * ip[None, :])).sum(axis=1)
                var_th = var_marg + (B2 * 2 * L * cu * ip[None, :]).sum(axis=1)
                var_ps = (B2 * (su * ic[None, :] + (1 - L) ** 2 * tau[None, :] * ip[None, :] - 2 * (1 - L) * cu * ip[None, :])).sum(axis=1)
                cov_tp = (B2 * (-su * ic[None, :] + L * (1 - L) * tau[None, :] * ip[None, :] + (1 - 2 * L) * cu * ip[None, :])).sum(axis=1)
                r['gold_only'] = dict(est=B @ muG, se=np.sqrt(np.maximum(var_go, 0)), unsup=unsup, zv=zv)
            r['ppi_marginal'] = dict(est=th, se=np.sqrt(np.maximum(var_marg, 0)), unsup=unsup, zv=zv)
            r['ours'] = dict(est=th, se=np.sqrt(np.maximum(var_th, 0)), unsup=unsup, pest=B @ mut - th,
                             pse=np.sqrt(np.maximum(var_ps, 0)), lam=lam, cov_tp=cov_tp, zv=zv)
            rows[n] = r
        return out, rows


def masks(m):
    """Prespecified feature masks (eval_PREREG §1.1). Policy is a tag, separate from the effect-size strata."""
    D = m.D; th = np.asarray(m.theta); thf = np.asarray(m.theta_fine)
    exact_null = np.abs(th) < 1e-12
    nonnull = ~exact_null
    near = nonnull & (np.abs(th) < DELTA)
    signal = nonnull & ~near
    null_orig = exact_null & (np.abs(thf) < 1e-12)       # null on the fine target as well
    null_struct = exact_null & ~(np.abs(thf) < 1e-12)    # zero only because pruning removed the split
    policy = np.zeros(D, bool); policy[m.policy] = True
    return dict(nonnull=nonnull, near=near, signal=signal, null_orig=null_orig, null_struct=null_struct, policy=policy)


def summarize(m, recs, reps):
    """recs: list of dict(est, se, unsup[, pest, pse]) over draws.
    Declaration (common to both interval kinds): supported and unadjusted marginal 95% interval excludes 0.
    'by_style': reporting interval z = Phi^-1(1 - R q / (2D)) on the same declared set (BY 2005 form);
    it changes coverage only, never the declared set or the wrong-sign numerator."""
    D, th = m.D, np.asarray(m.theta); M = masks(m)
    res = {}
    for kind in ('unadjusted', 'by_style'):
        legacy = {k: dict(decl=0, cov=0, wrong=0) for k in ('signal', 'policy', 'near-null', 'null')}
        st = {k: dict(decl=0, cov=0, wrong=0, by_contains0=0) for k in ('nonnull', 'signal', 'near', 'policy', 'null_orig', 'null_struct')}
        sup = cov_sup = 0; widths = []; jcov = 0; per_feat = [[0, 0] for _ in range(D)]
        null_orig_draw = []                                    # per-draw false-declaration share (cluster unit = draw)
        null_zv = 0                                            # diagnostic: null_orig declarations with a zero-variance supported cell
        for r in recs:
            lo0 = r['est'] - Z95 * r['se']; hi0 = r['est'] + Z95 * r['se']
            decl = [j for j in range(D) if not r['unsup'][j] and (lo0[j] > 0 or hi0[j] < 0)]
            z = Z95 if kind == 'unadjusted' or not decl else NB.inv_cdf(1 - len(decl) * Q_FCR / (2 * D))
            for j in range(D):
                if r['unsup'][j]:
                    continue
                sup += 1; cov_sup += abs(r['est'][j] - th[j]) <= Z95 * r['se'][j]; widths.append(2 * Z95 * r['se'][j])
                if 'pest' in r:
                    jcov += (abs(r['est'][j] - th[j]) <= Z_JOINT * r['se'][j]) and (abs(r['pest'][j] - m.psi[j]) <= Z_JOINT * r['pse'][j])
            for j in decl:
                covj = bool(abs(r['est'][j] - th[j]) <= z * r['se'][j])
                wr = bool(np.sign(r['est'][j]) != np.sign(th[j])) if M['nonnull'][j] else True
                c0 = bool(abs(r['est'][j]) <= z * r['se'][j])
                k = m.cls[j]; legacy[k]['decl'] += 1; legacy[k]['cov'] += covj; legacy[k]['wrong'] += wr
                per_feat[j][0] += 1; per_feat[j][1] += wr
                if M['null_orig'][j] and 'zv' in r and r['zv'][j]:
                    null_zv += 1
                for name in st:
                    if M[name][j]:
                        st[name]['decl'] += 1; st[name]['cov'] += covj; st[name]['wrong'] += wr; st[name]['by_contains0'] += c0
            no = np.where(M['null_orig'])[0]
            if len(no):
                null_orig_draw.append(sum(1 for j in decl if M['null_orig'][j]) / len(no))
        n_nonnull = int(M['nonnull'].sum()); n_no = int(M['null_orig'].sum())
        nn = st['nonnull']
        cov_ = nn['cov'] / nn['decl'] if nn['decl'] else None
        wrong_ = nn['wrong'] / nn['decl'] if nn['decl'] else None
        rate_ = nn['decl'] / (n_nonnull * reps) if n_nonnull else None
        null_rate = st['null_orig']['decl'] / (n_no * reps) if n_no else None
        tol = 1.96 * math.sqrt(0.05 * 0.95 / reps) if n_no else None          # independent unit = outer replicate
        reasons = []
        if not nn['decl']:
            reasons.append('no declared non-null')
        else:
            if cov_ < 0.93: reasons.append('coverage')
            if wrong_ > 0.05: reasons.append('wrong-sign')
        if rate_ is None or rate_ < 0.20: reasons.append('declaration rate')
        if null_rate is not None and null_rate > 0.05 + tol: reasons.append('null false-declaration')
        h2 = dict(nonnull_coverage=cov_, nonnull_wrong=wrong_, nonnull_decl_rate=rate_,
                  null_false_decl=null_rate, null_target=0.05, null_tol=tol,
                  null_draw_sd=float(np.std(null_orig_draw, ddof=1)) if len(null_orig_draw) > 1 else None,
                  null_condition='NA (no exact-null feature on fine and coarse target)' if n_no == 0 else 'evaluated',
                  pass_marginal=not reasons, fail_reasons_marginal=reasons, null_decl_count=st['null_orig']['decl'], n_null_features=n_no, null_decl_with_zero_var_cell=null_zv)
        res[kind] = dict(h2=h2, strata=st, strata_legacy=legacy, per_feature=per_feat,
                         supported_rate=sup / (D * reps), coverage_supported=cov_sup / max(sup, 1),
                         mean_width=float(np.mean(widths)) if widths else None,
                         joint_coverage=(jcov / max(sup, 1)) if recs and 'pest' in recs[0] else None)
    return res


def mc_vs_analytic(m, recs):
    """T4 input (fine split, dedicated T4 stream): per feature over supported draws,
    theta: mean(se^2) vs var(theta_hat); psi: mean(pse^2) vs var(psi_hat); rel_err = analytic/MC - 1, pass |rel_err| <= 0.10;
    cross: mean analytic cov(theta_hat, psi_hat) vs MC cov, compared on the correlation scale, pass |d_rho| <= 0.05.
    mc_se_rel = sqrt(2/(n_sup-1)) is reported. Evaluable: n_sup >= 400 and MC variances > 0; otherwise NA."""
    out = []
    for j in range(m.D):
        R = [r for r in recs if not r['unsup'][j]]; k = len(R)
        if k < 3:
            out.append(dict(n_sup=k, evaluable=False)); continue
        e = np.array([r['est'][j] for r in R]); pe = np.array([r['pest'][j] for r in R])
        vt, vp = float(np.var(e, ddof=1)), float(np.var(pe, ddof=1)); c = float(np.cov(e, pe)[0, 1])
        at = float(np.mean([r['se'][j] ** 2 for r in R])); apv = float(np.mean([r['pse'][j] ** 2 for r in R]))
        ac = float(np.mean([r['cov_tp'][j] for r in R]))
        ok = k >= 400 and vt > 0 and vp > 0
        rt = at / vt - 1 if ok else None; rp = apv / vp - 1 if ok else None
        sce = (ac - c) / math.sqrt(vt * vp) if ok else None   # standardized covariance error on the common MC scale
        out.append(dict(n_sup=k, evaluable=bool(ok), mc_se_rel=math.sqrt(2 / (k - 1)),
                        theta=dict(mc_var=vt, analytic_var=at, rel_err=rt, pass_=(abs(rt) <= 0.10) if ok else None),
                        psi=dict(mc_var=vp, analytic_var=apv, rel_err=rp, pass_=(abs(rp) <= 0.10) if ok else None),
                        cross=dict(mc_cov=c, analytic_cov=ac, cross_std_cov_error=sce, pass_=(abs(sce) <= 0.05) if ok else None)))
    return out


T4_REPS, T4_BUDGETS = 20000, [800, 1600]   # N2 A (PI 2026-12-20): 5,000 -> 20,000, thresholds unchanged


def t4_check(fam, seed):
    m = Model(fam, seed, 'fine', None, True)
    recs = {n: [] for n in T4_BUDGETS}
    for _ in range(T4_REPS):
        _, rows = m.replicate(T4_BUDGETS)
        for n in T4_BUDGETS:
            recs[n].append(rows[n]['ours'])
    res = {str(n): mc_vs_analytic(m, recs[n]) for n in T4_BUDGETS}
    expected = len(T4_BUDGETS) * m.D * 3
    flags = [x[q]['pass_'] for n in res for x in res[n] if x['evaluable'] for q in ('theta', 'psi', 'cross')]
    na = [f'n={n} x{j + 1}' for n in res for j, x in enumerate(res[n]) if not x['evaluable']]
    status = 'undetermined (NA checks)' if na else ('pass' if all(flags) else 'fail')
    return dict(reps=T4_REPS, features=res, expected_checks=expected, evaluable_checks=len(flags), passed=int(sum(flags)),
                na_features=na, status=status)


def run_regime(fam, split, seed, reps, dof, budgets):
    """For split == 'merge' the partition is re-pruned per budget (planning n = budget); the split sample,
    and therefore the fine tree, is identical across budgets because the seed is reset per model."""
    results = {}
    plans = budgets if split == 'merge' else [None]
    for n_plan in plans:
        m = Model(fam, seed, split, n_plan, dof)
        bud = [n_plan] if split == 'merge' else budgets
        recs = {n: {k: [] for k in ('gold_only', 'ppi_marginal', 'ours')} for n in bud}; prox = []
        for _ in range(reps):
            po, rows = m.replicate(BUDGETS if split == 'fine' else bud)
            prox.append(po['proxy_only'])
            for n in bud:
                for k in recs[n]:
                    recs[n][k].append(rows[n][k])
        meta = dict(cells=m.C, partition=[sorted(int(p) for p in L) for L in m.leaves], theta=[round(float(v), 5) for v in m.theta],
                    psi=[round(float(v), 5) for v in m.psi], classes=m.cls,
                    theta_fine=[round(float(v), 5) for v in m.theta_fine],
                    resolution=dict(sign_changed=[j for j in range(m.D) if np.sign(round(m.theta[j], 12)) != np.sign(round(m.theta_fine[j], 12))],
                                    abs_diff=[round(float(abs(a - b)), 5) for a, b in zip(m.theta, m.theta_fine)]))
        for n in bud:
            results[str(n)] = dict(meta=meta, arms={k: summarize(m, v, reps) for k, v in recs[n].items()},
                                   proxy_only=summarize(m, prox, reps))
    return results


PLAN_PILOT = 200
PLAN_Z = 1.959964 + 0.841621          # two-sided 5% test at 80% power
PLAN_GRID = [400, 800, 1600]
GATE_REGIMES = [(f, sp, n) for f in ('A', 'B') for sp, n in (('fine', 800), ('fine', 1600), ('merge', 400), ('merge', 800), ('merge', 1600))]
PRIMARY_ARM, PRIMARY_INTERVAL = 'ours', 'by_style'
MANIFEST_FILES = ['eval_PREREG.md', 'eval_harness.py', 'sst2_smoke.py', 'planner_lock.json', 'dev_results.json',
                  'dev_results_v2_expectedvar.json', 'dev_results_v4_t4r5000.json']


def _grid(v):
    return next((g for g in PLAN_GRID if g >= v), None)     # None = above 1600 (right-censored)


def planner_lock(fam, reps):
    """DEV task: lock target IDs (|theta| >= DELTA on the DEV fine target), the planner rule's recommendation
    (median over DEV replicates of the uncapped max_j n_j, rounded up to the grid) and the support-only one."""
    m = Model(fam, DEV_SEED + 1, 'fine', None, True)
    targets = [j for j in range(m.D) if abs(m.theta[j]) >= DELTA]
    cmass = np.array([m.split_mass[L].sum() for L in m.leaves])
    n_sup = {j: MERGE_EXPECTED / cmass[m.B[j] != 0].min() for j in targets}
    uncapped = []; power_used = power_binding = 0
    for _ in range(reps):
        _, rows = m.replicate([PLAN_PILOT])
        pr = rows[PLAN_PILOT]['ours']; nj = []
        for j in targets:
            if pr['unsup'][j] or abs(pr['est'][j]) < 1e-12:
                nj.append(n_sup[j])
            else:
                npow = PLAN_PILOT * (PLAN_Z * pr['se'][j] / abs(pr['est'][j])) ** 2
                power_used += 1; power_binding += npow > n_sup[j]
                nj.append(max(npow, n_sup[j]))
        uncapped.append(max(nj))
    med = float(np.median(uncapped)); sup_only = max(n_sup.values())
    return dict(family=fam, targets=targets, n_sup={str(k): round(float(v), 1) for k, v in n_sup.items()},
                planner_uncapped_median=round(med, 1), planner_n=_grid(med),
                support_only_uncapped=round(float(sup_only), 1), support_only_n=_grid(sup_only),
                fixed_n=PLAN_GRID[-1], dev_reps=reps,
                power_branch_rate=power_used / (reps * len(targets)), power_binding_rate=power_binding / (reps * len(targets)),
                dev_uncapped_quantiles={q: round(float(np.quantile(uncapped, q)), 1) for q in (0.1, 0.5, 0.9)})


def planner_apply(fam, seed, reps, lock):
    """Planner-EVAL task (separate stream seed): apply the locked budgets once; score the fraction of locked
    target features declared with the correct sign. A censored recommendation (None) is never scored as success."""
    m = Model(fam, seed, 'fine', None, True)
    T = lock['targets']
    arms = {'planner': lock['planner_n'], 'support_only': lock['support_only_n'], 'fixed_1600': lock['fixed_n']}
    frac = {k: [] for k in arms}; minsuff = []
    def resolved(r):
        ok = 0
        for j in T:
            lo, hi = r['est'][j] - Z95 * r['se'][j], r['est'][j] + Z95 * r['se'][j]
            ok += (not r['unsup'][j]) and (lo > 0 or hi < 0) and np.sign(r['est'][j]) == np.sign(m.theta[j])
        return ok / len(T)
    for _ in range(reps):
        _, rows = m.replicate(PLAN_GRID)
        fr = {g: resolved(rows[g]['ours']) for g in PLAN_GRID}
        minsuff.append(next((g for g in PLAN_GRID if fr[g] >= 0.80), None))
        for k, n in arms.items():
            if n is not None:
                frac[k].append(fr[n])
    out = {k: dict(n=arms[k], resolved_mean=(float(np.mean(v)) if v else None), censored=arms[k] is None) for k, v in frac.items()}
    pn = arms['planner']
    comp = [x for x in minsuff if x is not None] if pn is not None else []
    out['secondary'] = dict(
        min_sufficient_n_counts={str(g): int(sum(x == g for x in minsuff)) for g in PLAN_GRID},
        none_sufficient_in_grid=int(sum(x is None for x in minsuff)),
        recommendation_censored=pn is None, comparable_replicates=len(comp),
        over_recommend_rate=(float(np.mean([pn > x for x in comp])) if comp else None),
        under_recommend_rate=(float(np.mean([pn < x for x in comp])) if comp else None),
        power_branch_rate_dev=lock['power_branch_rate'], power_binding_rate_dev=lock['power_binding_rate'])
    out['locked_targets_apply_theta'] = {str(j): float(m.theta[j]) for j in T}   # scored as-is, even if |theta| < DELTA or 0
    out['h3_decision_endpoint'] = dict(pass_=(out['planner']['resolved_mean'] is not None and out['planner']['resolved_mean'] >= 0.80),
                                       note='planner n censored -> fail' if arms['planner'] is None else 'evaluated')
    out['saturation'] = lock['planner_n'] == lock['support_only_n']
    out['h3_width_factor_1p5'] = 'not evaluated in T5b (PD L290 sampling-width clause remains unverified)'
    return out


def primary_gate(res):
    """10 prespecified regimes. A merge regime whose partition equals the fine partition of the same family
    is the same estimand: reported, counted once (fine). Null tolerance is Bonferroni over k = number of counted
    regimes that carry an exact-null feature: z_k = Phi^-1(1 - 0.025/k), unit = outer replicate."""
    cells = []
    for f, sp, n in GATE_REGIMES:
        key = f'{f}-{sp}-{n}'
        x = res['regimes'].get(f'{f}-{sp}', {}).get(str(n))
        fx = res['regimes'].get(f'{f}-fine', {}).get(str(n))
        if x is None or fx is None:
            cells.append(dict(key=key, status='missing', reason='cell or paired fine cell absent')); continue
        dup = sp == 'merge' and x['meta']['partition'] == fx['meta']['partition'] and x['meta']['theta'] == fx['meta']['theta']
        cells.append(dict(key=key, status='duplicate-of-fine' if dup else 'counted',
                          h=x['arms'][PRIMARY_ARM][PRIMARY_INTERVAL]['h2']))
    keys = [c['key'] for c in cells]
    assert len(keys) == 10 and len(set(keys)) == 10
    counted = [c for c in cells if c['status'] == 'counted']
    k = sum(1 for c in counted if c['h']['n_null_features'] > 0)
    zk = NB.inv_cdf(1 - 0.025 / k) if k else None
    for c in cells:
        if c['status'] != 'counted':
            c.update(pass_=None if c['status'] == 'duplicate-of-fine' else False); c.pop('h', None); continue
        h = c.pop('h'); rs = [r for r in h['fail_reasons_marginal'] if r != 'null false-declaration']
        tol = zk * math.sqrt(0.05 * 0.95 / res['reps']) if h['n_null_features'] else None
        if tol is not None and h['null_false_decl'] > 0.05 + tol:
            rs.append('null false-declaration')
        c.update(pass_=not rs, fail_reasons=rs, null_rate=h['null_false_decl'], null_cap=(0.05 + tol) if tol else None,
                 coverage=h['nonnull_coverage'], wrong=h['nonnull_wrong'], decl_rate=h['nonnull_decl_rate'])
    missing = [c['key'] for c in cells if c['status'] == 'missing']
    return dict(arm=PRIMARY_ARM, interval=PRIMARY_INTERVAL, k_null_regimes=k, z_k=zk, cells=cells, counted=len(counted),
                missing=missing, h2_pass=(not missing) and bool(counted) and all(c['pass_'] for c in counted))


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


PILOT = pathlib.Path('/home/ubuntu/.hermes/shared/bot_debates/future-core-bhati-topic-20261209/e6_v3/pilot')
EXTERNAL = {
    'leader_checks/fixture_results_dc.json': HERE.parent.parent / 'leader_checks' / 'fixture_results_dc.json',
    'pilot/pilot.py': PILOT / 'pilot.py', 'pilot/label_sst2.py': PILOT / 'label_sst2.py',
    'pilot/mpaa/src/__init__.py': PILOT / 'mpaa' / 'src' / '__init__.py',
    'pilot/mpaa/src/explainers/__init__.py': PILOT / 'mpaa' / 'src' / 'explainers' / '__init__.py',
    'pilot/mpaa/src/explainers/robust_proxy.py': PILOT / 'mpaa' / 'src' / 'explainers' / 'robust_proxy.py',
    'pilot/data/sst2_items.csv': PILOT / 'data' / 'sst2_items.csv',
    'pilot/data/labels_P1.jsonl': PILOT / 'data' / 'labels_P1.jsonl', 'pilot/data/labels_P2.jsonl': PILOT / 'data' / 'labels_P2.jsonl',
    'pilot/data/labels_P3.jsonl': PILOT / 'data' / 'labels_P3.jsonl',
    'pilot/data/data/train-00000-of-00001.parquet': PILOT / 'data' / 'data' / 'train-00000-of-00001.parquet',
}
SMOKE_ENV_CMD = ['/usr/bin/python3', '-c', 'import sys,numpy,pandas,scipy,sklearn,pyarrow;print(sys.version.split()[0],numpy.__version__,pandas.__version__,scipy.__version__,sklearn.__version__,"pyarrow",pyarrow.__version__)']
FIXED_CONFIG = dict(reps=500, families=['A', 'B'], splits=['fine', 'merge'], budgets=BUDGETS, delta=DELTA,
                    merge_expected=MERGE_EXPECTED, t4_reps=T4_REPS, gate_regimes=[f'{f}-{sp}-{n}' for f, sp, n in GATE_REGIMES],
                    primary=[PRIMARY_ARM, PRIMARY_INTERVAL])


def env_now():
    import platform, subprocess
    r = subprocess.run(SMOKE_ENV_CMD, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip(), 'smoke interpreter check failed'
    return dict(python=platform.python_version(), numpy=np.__version__, python_executable=sys.executable, smoke=r.stdout.strip())


def build_manifest():
    return dict(files={f: sha(HERE / f) for f in MANIFEST_FILES}, external={k: sha(v) for k, v in EXTERNAL.items()},
                env=env_now(), config=FIXED_CONFIG)


def check_manifest(digest, commit2, commitc):
    """EVAL/replay guard. The posted MANIFEST digest is an independent CLI input; every required file, external
    input, environment field and the fixed config are recomputed and compared; SEED.json must bind digest + nonces."""
    assert sha(HERE / 'MANIFEST.json') == digest, 'MANIFEST.json does not match the posted digest'
    man = json.load(open(HERE / 'MANIFEST.json')); now = build_manifest()
    for x in (man, now):
        x['env'].pop('python_executable', None)          # recorded, not compared (verifiers may use another path)
    assert man == now, 'manifest content differs from current files, external inputs, environment or config'
    sd = json.load(open(HERE / 'SEED.json'))
    assert sd['manifest_sha256'] == digest, 'SEED.json is bound to a different manifest'
    assert commit2 and commitc, '--commit-ext-claude-2 and --commit-ext-codex (posted sha256(nonce)) are required'
    assert sd['commit_ext_claude_2'] == commit2 and sd['commit_ext_codex'] == commitc, 'SEED.json commits differ from the posted commits'
    assert hashlib.sha256(sd['nonce_ext_claude_2'].encode()).hexdigest() == commit2, 'nonce (ext-claude-2) does not match its commit'
    assert hashlib.sha256(sd['nonce_ext_codex'].encode()).hexdigest() == commitc, 'nonce (ext-codex) does not match its commit'
    seed = int(hashlib.sha256((digest + sd['nonce_ext_claude_2'] + sd['nonce_ext_codex']).encode()).hexdigest()[:8], 16)
    assert seed == sd['seed'], 'seed derivation mismatch'
    return seed


def publish(obj, out):
    """Write to a temp file, then link to the final name (fails if it exists: no-clobber)."""
    import os, tempfile
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix='.tmp_', suffix='.json')
    with os.fdopen(fd, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    try:
        os.link(tmp, out)
    finally:
        os.unlink(tmp)


if __name__ == '__main__':
    if not __debug__:
        sys.exit('refusing to run under python -O: seal and gate checks are assert statements')
    ap = argparse.ArgumentParser()
    ap.add_argument('--regress', action='store_true')
    ap.add_argument('--mode', choices=['dev', 'lock-planner', 'manifest', 'eval', 'replay'], default='dev')
    ap.add_argument('--reps', type=int, default=500)
    ap.add_argument('--manifest-digest', default=None)
    ap.add_argument('--commit-ext-claude-2', default=None); ap.add_argument('--commit-ext-codex', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.regress:
        m = Model('A', DEV_SEED, 'fine', None, dof=False)
        ref = json.load(open(HERE.parent.parent / 'leader_checks' / 'fixture_results_dc.json'))
        assert m.cls == ref['feature_class'], (m.cls, ref['feature_class'])
        recs = {n: [] for n in BUDGETS}; grecs = {n: [] for n in BUDGETS}
        for _ in range(ref['reps']):
            _, rows = m.replicate(BUDGETS)
            for n in BUDGETS:
                recs[n].append(rows[n]['ours']); grecs[n].append(rows[n]['gold_only'])
        bad = 0
        for n in BUDGETS:
            for arm, rr, key in (('ours', recs, 'ours'), ('gold', grecs, 'gold')):
                s = summarize(m, rr[n], ref['reps'])['unadjusted']; R = ref[key][str(n)]
                mine = (s['coverage_supported'], s['supported_rate'], s['mean_width'],
                        sum(v['decl'] for v in s['strata_legacy'].values()))
                theirs = (R['coverage'], 1 - R['unsupported_rate'], R['mean_width'], R['declared'])
                ok = all((x is None and y is None) or (x is not None and y is not None and abs(x - y) < 1e-9) for x, y in zip(mine, theirs))
                for k in ('signal', 'policy', 'near-null', 'null'):
                    ok &= [s['strata_legacy'][k]['decl'], s['strata_legacy'][k]['cov']] == R['decl_cov'][k]
                bad += not ok
                print('regress', arm, n, 'OK' if ok else f'MISMATCH {mine} vs {theirs}')
        json.dump(dict(mode='regress', mismatches=bad), open(a.out, 'w'))
        sys.exit(1 if bad else 0)
    out = pathlib.Path(a.out)
    if a.mode == 'lock-planner':
        json.dump({f: planner_lock(f, 200) for f in ('A', 'B')}, open(out, 'w'), indent=1, default=float); sys.exit(0)
    if a.mode == 'manifest':
        json.dump(build_manifest(), open(out, 'w'), indent=1); sys.exit(0)
    if a.mode in ('eval', 'replay'):
        assert a.manifest_digest, '--manifest-digest (posted MANIFEST sha256) is required'
        seed = check_manifest(a.manifest_digest, a.commit_ext_claude_2, a.commit_ext_codex); assert a.reps == FIXED_CONFIG['reps'], 'EVAL reps fixed at 500'
        primary = (HERE / 'eval_results.json').resolve()
        if a.mode == 'eval':
            assert out.resolve() == primary, 'primary output path is fixed'
        else:
            assert out.resolve() != primary, 'replay must not overwrite the primary file'
        assert not out.exists(), 'output exists; refusing to overwrite'
        lock = json.load(open(HERE / 'planner_lock.json'))
    else:
        seed = DEV_SEED; lock = None
    # scientific result object; run metadata (mode) goes to a separate <out>.run.json so eval and replay compare byte-wise
    res = dict(seed=seed, reps=a.reps, delta=DELTA, merge_expected=MERGE_EXPECTED, variance='poststratified (N1 A)', regimes={})
    for fam in ('A', 'B'):
        for split in ('fine', 'merge'):
            res['regimes'][f'{fam}-{split}'] = run_regime(fam, split, seed, a.reps, True, BUDGETS)
            print('done', fam, split, flush=True)
    res['primary_gate'] = primary_gate(res)
    res['t4'] = {f: t4_check(f, seed + 2) for f in ('A', 'B')} if a.mode != 'dev' or a.reps >= 500 else 'skipped in short dev run'
    if lock is not None:
        res['planner'] = {f: planner_apply(f, seed + 1, a.reps, lock[f]) for f in ('A', 'B')}
    if a.mode in ('eval', 'replay'):
        publish(res, out)
    else:
        json.dump(res, open(out, 'w'), indent=1, default=float)
    json.dump(dict(mode=a.mode, out=str(out), manifest_digest=a.manifest_digest), open(str(out) + '.run.json', 'w'), indent=1)
