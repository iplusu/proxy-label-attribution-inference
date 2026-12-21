"""E4 pilot: paired attribution under swapped label-generation policies, gold-budget curve.

Model: logistic regression; global signed attribution of feature j = beta_j * E|x_j - mu_j|
(mean |interventional linear SHAP| with the sign of beta_j). Directions are therefore sign(beta_j).
ponytail: linear model so SHAP is closed-form and PPI/sandwich inference is exact-asymptotic;
          swap in a nonlinear model + Whitehouse-style orthogonal SHAP scores for the full study.

Methods (single proxy source = policy P2, gold budget n):
  ours_layered  policy-knowledge layer (features not named by the policy: proxy CI sign) + gold layer
            (features named by the policy: PPI++ CI sign). Assumes the exclusion restriction.
  ours      PPI++ rectifier on the logistic M-estimator, sqrt-n sandwich CI, abstain if CI contains 0.
            n=0: label-policy-knowledge layer (abstain on features named by the annotation policy).
  proxy     naive proxy-trained model, its own CI (no gold, no policy knowledge)        [n=0 only]
  gold_al   gold-only active baseline (uncertainty sampling), gold-only sandwich CI
  sif       source-aware influence (Zhang et al. NeurIPS'22) adapted to one source: drop proxy-labeled
            points whose up-weighting raises the gold-validation loss, refit on proxy labels
  jst       model differencing (Haldar et al. 2023, joint-surrogate-tree idea): depth-3 tree on the
            disagreement of proxy vs gold-only models; split features use the gold-only CI sign
  mpaa      Zhang et al. 2611.04997 public code: compatible_target_sign over K=3 proxies, budget r=1
  oracle    full-gold retrain on the whole pool (reference)
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "mpaa"))
from src.explainers.robust_proxy import compatible_target_sign, compatible_target_intervals  # 2611.04997

RIDGE, Z = 1e-3, 1.96
BUDGETS = [0, 25, 50, 100, 200, 400, 800, 1600]
SEEDS = 50


# ---------------------------------------------------------------- logistic M-estimation
def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(X, t, w):
    """argmin sum_i w_i * logloss(x_i, t_i) + RIDGE/2 |theta|^2  (weights may be negative: PPI)."""
    def f(th):
        z = X @ th
        ll = np.logaddexp(0, z) - t * z
        return w @ ll + RIDGE / 2 * th @ th, X.T @ (w * (sig(z) - t)) + RIDGE * th
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def hess(X, th):
    p = sig(X @ th)
    return (X * (p * (1 - p))[:, None]).T @ X / len(X) + RIDGE * np.eye(X.shape[1])


def score(X, t, th):
    return X * (sig(X @ th) - t)[:, None]


def mle(X, t):
    """Plain fit + sandwich SE."""
    th = fit(X, t, np.full(len(X), 1 / len(X)))
    Hi = np.linalg.inv(hess(X, th))
    V = Hi @ np.cov(score(X, t, th).T) @ Hi / len(X)
    return th, np.sqrt(np.diag(V))


def ppi(X, f, G, yG):
    """PPI++ (power-tuned) with gold subset G of the pool. Returns theta, SE, lambda, psi, SE_psi.
    estimator = (1/N) sum_N u_i + (1/n) sum_G v_i; G subset of pool -> overlap term Cov(u,v)/N."""
    N, n = len(X), len(G)

    def est(lam):
        w = np.full(N, lam / N)
        Xs, ts, ws = np.vstack([X, X[G], X[G]]), np.r_[f, f[G], yG], np.r_[w, np.full(n, -lam / n), np.full(n, 1 / n)]
        th = fit(Xs, ts, ws)
        Hi = np.linalg.inv(hess(X, th))  # gold-loss Hessian is label-free for logistic
        U = -score(X, f, th) @ Hi       # rows: -H^-1 g_f
        Yv = -score(X[G], yG, th) @ Hi  # rows: -H^-1 g_y on G
        return th, U, Yv

    th, U, Yv = est(1.0)
    CUY = np.trace(np.cov(U[G].T, Yv.T)[: X.shape[1], X.shape[1]:])
    lam = float(np.clip(CUY / np.trace(np.cov(U.T)), 0, 1))
    th, U, Yv = est(lam)
    u, v = lam * U, Yv - lam * U[G]
    d = X.shape[1]
    cov = lambda A, B: np.cov(A.T, B.T)[:d, d:]
    V = np.cov(u.T) / N + np.cov(v.T) / n + (cov(u[G], v) + cov(v, u[G])) / N
    # psi = theta_f(N) - theta_PP ;  theta_f linearization w_i = -H_f^-1 g_f(theta_f)
    thf = fit(X, f, np.full(N, 1 / N))
    W = -score(X, f, thf) @ np.linalg.inv(hess(X, thf))
    a = W - u
    Vp = np.cov(a.T) / N + np.cov(v.T) / n - (cov(a[G], v) + cov(v, a[G])) / N
    return th, np.sqrt(np.diag(V)), lam, thf - th, np.sqrt(np.clip(np.diag(Vp), 0, None))


def signs(th, se):
    return np.where(th - Z * se > 0, 1, np.where(th + Z * se < 0, -1, 0))


# ---------------------------------------------------------------- comparators
def gold_active(X, y, n, rng):
    """Uncertainty sampling: random warm start (n/5), then 4 batches by |p-0.5| of current gold model."""
    lab = list(rng.choice(len(X), max(10, n // 5), replace=False))
    while len(lab) < n:
        th = fit(X[lab], y[lab], np.full(len(lab), 1 / len(lab)))
        unc = np.abs(sig(X @ th) - 0.5)
        unc[lab] = np.inf
        lab += list(np.argsort(unc)[: min(n - len(lab), max(1, (n - n // 5) // 4 + 1))])
    return mle(X[lab], y[lab])


def sif(X, f, G, yG):
    thf = fit(X, f, np.full(len(X), 1 / len(X)))
    Hi = np.linalg.inv(hess(X, thf))
    gval = score(X[G], yG, thf).mean(0)
    harm = -(score(X, f, thf) @ Hi) @ gval   # d val-loss / d upweight_i
    keep = harm <= 0
    return mle(X[keep], f[keep])


def jst(X, f, G, yG):
    thp, sep = mle(X, f)
    thg, seg = mle(X[G], yG)
    dis = (X @ thp > 0) != (X @ thg > 0)
    flag = np.zeros(X.shape[1], bool)
    if dis.any() and not dis.all():
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0).fit(X[:, 1:], dis)
        flag[1:] = tree.feature_importances_ > 0
    return np.where(flag, signs(thg, seg), signs(thp, sep)), flag


def mpaa(X, proxies):
    """2611.04997: per-proxy global signed attribution, compatible-target sign with budget r=1 (K=3).
    clean_tolerance = 1.96 * max proxy SE (sampling-error budget)."""
    scale = np.abs(X - X.mean(0)).mean(0)
    A, S = zip(*[(lambda r: (r[0] * scale, r[1] * scale))(mle(X, p)) for p in proxies])
    A, S = np.array(A), np.array(S)
    out, width = [], []
    for j in range(1, X.shape[1]):
        tol = Z * S[:, j].max()
        s = compatible_target_sign(A[:, j], 1, clean_tolerance=tol)
        iv = compatible_target_intervals(A[:, j], 1, clean_tolerance=tol)
        out.append(0 if s is None else s)
        width.append(sum(b - a for a, b in iv) / scale[j] if iv else np.nan)  # back to beta units
    return np.r_[0, out], np.nanmean(width)


# ---------------------------------------------------------------- metrics
def metrics(dec, truth, se=None, th=None, beta_true=None, target=None):
    dec, truth = dec[1:], truth[1:]  # drop intercept
    nz = truth != 0
    m = {"recall": np.mean(dec[nz] == truth[nz]), "abstain": np.mean(dec == 0), "abstain_nz": np.mean(dec[nz] == 0),
         "wrong": np.mean((dec != 0) & (dec != truth)),
         "target_wrong": np.mean((dec[target] != 0) & (dec[target] != truth[target])) if target is not None else np.nan}
    if se is not None:
        m["ci_width"] = np.mean(2 * Z * se[1:])
        if beta_true is not None:
            m["coverage"] = np.mean(np.abs(th[1:] - beta_true[1:]) <= Z * se[1:])
    return m


def run(name, X, y, proxies, single, truth, beta_true, policy_feats, rng0=0):
    """proxies: dict of proxy label vectors; single: key of the single-source proxy."""
    f = proxies[single]
    K3 = [proxies[k] for k in proxies]
    rows = []
    tgt = np.zeros(X.shape[1] - 1, bool); tgt[np.array(policy_feats) - 1] = True
    th_o, se_o = mle(X, y)
    rows.append({"dataset": name, "method": "oracle", "n": len(X), "seed": 0,
                 **metrics(signs(th_o, se_o), truth, se_o, th_o, beta_true, tgt)})
    thp, sep = mle(X, f)
    rows.append({"dataset": name, "method": "proxy", "n": 0, "seed": 0, **metrics(signs(thp, sep), truth, sep, thp, beta_true, tgt)})
    pk = signs(thp, sep); pk[policy_feats] = 0
    rows.append({"dataset": name, "method": "ours", "n": 0, "seed": 0, **metrics(pk, truth, target=tgt)})
    md, mw = mpaa(X, K3)
    for n in BUDGETS:
        rows.append({"dataset": name, "method": "mpaa", "n": n, "seed": 0, **metrics(md, truth, target=tgt), "ci_width": mw})
    for n in BUDGETS[1:]:
        for s in range(SEEDS):
            rng = np.random.default_rng(1000 * n + s + rng0)
            G = rng.choice(len(X), n, replace=False)
            th, se, lam, psi, sepsi = ppi(X, f, G, y[G])
            rows.append({"dataset": name, "method": "ours", "n": n, "seed": s, "lambda": lam,
                         **metrics(signs(th, se), truth, se, th, beta_true, tgt),
                         "psi_detect": np.mean(signs(psi, sepsi)[policy_feats] != 0)})
            lay = signs(thp, sep); lay[policy_feats] = signs(th, se)[policy_feats]  # policy layer + gold layer
            rows.append({"dataset": name, "method": "ours_layered", "n": n, "seed": s, **metrics(lay, truth, target=tgt)})
            tha, sea = gold_active(X, y, n, rng)
            rows.append({"dataset": name, "method": "gold_al", "n": n, "seed": s,
                         **metrics(signs(tha, sea), truth, sea, tha, beta_true, tgt)})
            ths, ses = sif(X, f, G, y[G])
            rows.append({"dataset": name, "method": "sif", "n": n, "seed": s, **metrics(signs(ths, ses), truth, ses, ths, beta_true, tgt)})
            dj, _ = jst(X, f, G, y[G])
            rows.append({"dataset": name, "method": "jst", "n": n, "seed": s, **metrics(dj, truth, target=tgt)})
        print(name, n, flush=True)
    return rows


# ---------------------------------------------------------------- data
THETA = np.array([0.0, 1.0, -0.8, 0.6, -0.5, 0.4, 0.0, 0.0, 0.0])  # intercept + 8 features
SYN_TARGET = [2, 6]  # policy-referenced features (x2: true negative; x6: true null)


def synthetic(N=8000, seed=0):
    rng = np.random.default_rng(seed)
    C = 0.3 * np.ones((8, 8)) + 0.7 * np.eye(8)
    Xr = rng.multivariate_normal(np.zeros(8), C, N)
    X = np.c_[np.ones(N), Xr]
    y = (rng.random(N) < sig(X @ THETA)).astype(float)

    def clean():  # P1: feature-independent 15% flips
        return np.where(rng.random(N) < 0.15, 1 - y, y)

    def shortcut():  # P2/P3: annotator heuristic keyed on x2 and x6 (independent draws, same rule)
        t = np.where(rng.random(N) < 0.10, 1 - y, y)
        t = np.where((Xr[:, 1] > 0.3) & (rng.random(N) < 0.7), 1, t)
        t = np.where((Xr[:, 5] > 0.8) & (rng.random(N) < 0.6), 1, t)
        return t.astype(float)
    return X, y, {"P2": shortcut(), "P3": shortcut(), "P1": clean()}, {"P2": None, "P1a": clean(), "P1b": clean()}


def text():
    sys.path.insert(0, str(ROOT))
    from label_sst2 import WORDS, VOCAB, tokens
    items = pd.read_csv(ROOT / "data" / "sst2_items.csv")
    lab = {p: {r["idx"]: r["label"] for r in map(json.loads, open(ROOT / "data" / f"labels_{p}.jsonl"))} for p in ["P1", "P2", "P3"]}
    for p in lab:
        items[p] = items.idx.map(lab[p])
    bad = (items[["P1", "P2", "P3"]] < 0).any(axis=1)
    requested = items.copy()  # all 8,000 sentences sent to the LLM, including the 3 unparsed ones
    items = items[~bad].reset_index(drop=True)
    feats = lambda S: np.c_[np.ones(len(S)), [[w in tokens(s) for w in WORDS] for s in S]].astype(float)
    X = feats(items.sentence)
    # truth: gold-trained attribution on the disjoint remainder of SST-2 (same filter): no id or sentence text sent to the LLM
    d = pd.read_parquet(ROOT / "data" / "data" / "train-00000-of-00001.parquet")
    d["sentence"] = d.sentence.str.strip()
    # v3 fix: exclude every requested id AND every requested sentence text (v2 excluded only the parsed ids)
    seen = set(requested.sentence.str.strip())
    d = d[(d.sentence.str.split().str.len() >= 6) & ~d.idx.isin(requested.idx) & ~d.sentence.isin(seen)].drop_duplicates("sentence")
    assert not (set(d.idx) & set(requested.idx)) and not (set(d.sentence) & seen)
    d = d[d.sentence.map(lambda s: bool(tokens(s) & set(WORDS)))]
    Xt = feats(d.sentence)
    bt, st = mle(Xt, d.label.values.astype(float))
    text.ref = (Xt, d.label.values.astype(float))  # reference set, reused by gbt.py
    pol = [1 + WORDS.index(w) for w in VOCAB["comedy"] + VOCAB["director"]]
    return X, items.label.values.astype(float), {k: items[k].values.astype(float) for k in ["P2", "P3", "P1"]}, \
        bt, signs(bt, st), pol, WORDS, len(d), int(bad.sum())


# ---------------------------------------------------------------- paired attribution table
def paired(X, labels, names, scale):
    out = {}
    for k, t in labels.items():
        th, se = mle(X, t)
        out[k] = (th, se)
    rows = []
    for j, nm in enumerate(names, 1):
        r = {"feature": nm}
        for k, (th, se) in out.items():
            r[k] = f"{th[j]*scale[j]:+.3f} [{(th[j]-Z*se[j])*scale[j]:+.3f},{(th[j]+Z*se[j])*scale[j]:+.3f}]"
            r[k + "_sign"] = int(signs(th, se)[j])
        rows.append(r)
    return pd.DataFrame(rows)


def selftest():
    """PPI++ CI must cover the true theta ~95% and recover shortcut-flipped directions; naive proxy must not."""
    X, y, P, _ = synthetic(N=8000, seed=1)
    thp, sep = mle(X, P["P2"])
    assert signs(thp, sep)[2] == 1, "shortcut should flip x2 to positive in the proxy model"
    cov, rec = [], []
    for s in range(30):
        G = np.random.default_rng(s).choice(len(X), 800, replace=False)
        th, se, *_ = ppi(X, P["P2"], G, y[G])
        cov.append(np.mean(np.abs(th[1:] - THETA[1:]) <= Z * se[1:]))
        rec.append(signs(th, se)[2] == -1)
    print("selftest coverage", np.mean(cov), "x2 recovered", np.mean(rec))
    assert 0.88 <= np.mean(cov) <= 0.99 and np.mean(rec) >= 0.8


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    rows = []
    # synthetic: correlated contamination (2 of 3 proxies share the shortcut) ...
    X, y, P, Pclean = synthetic()
    truth = np.sign(THETA).astype(int)
    rows += run("synthetic", X, y, P, "P2", truth, THETA, SYN_TARGET)
    # ... and the clean-majority regime that 2611.04997 is built for (mpaa row only)
    Pc = {"P2": P["P2"], "P1a": Pclean["P1a"], "P1b": Pclean["P1b"]}
    md, mw = mpaa(X, list(Pc.values()))
    tgt = np.zeros(8, bool); tgt[np.array(SYN_TARGET) - 1] = True
    for n in BUDGETS:
        rows.append({"dataset": "synthetic", "method": "mpaa_cleanmaj", "n": n, "seed": 0, **metrics(md, truth, target=tgt), "ci_width": mw})
    sc = np.abs(X - X.mean(0)).mean(0)
    paired(X, {"P0_gold": y, **P, "P1b_clean": Pclean["P1b"]}, [f"x{j}" for j in range(1, 9)], sc).assign(true_theta=THETA[1:]) \
        .to_csv(out / "paired_synthetic.csv", index=False)

    Xt, yt, Pt, bt, truth_t, pol, words, n_truth, n_bad = text()
    rows += run("sst2", Xt, yt, Pt, "P2", truth_t, bt, pol)
    sc = np.abs(Xt - Xt.mean(0)).mean(0)
    paired(Xt, {"P0_gold": yt, **Pt}, words, sc).assign(truth_sign=truth_t[1:]).to_csv(out / "paired_sst2.csv", index=False)
    agree = {k: float(np.mean(v == yt)) for k, v in Pt.items()}
    json.dump({"sst2_pool": len(Xt), "reference_fix": "v3: requested ids + exact texts excluded", "sst2_truth_n": n_truth, "unparsed_dropped": n_bad, "llm_agreement_with_gold": agree,
               "policy_feature_idx": pol}, open(out / "meta.json", "w"), indent=1)
    pd.DataFrame(rows).to_csv(out / "raw.csv", index=False)
    print("done")
