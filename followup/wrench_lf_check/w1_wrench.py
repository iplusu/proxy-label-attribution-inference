#!/usr/bin/env python3
"""W1: do labeling functions written by others reverse attribution signs against gold labels?
--structure  label-free counts only (pool size, features); never reads gold labels
--selftest   synthetic checks of the estimator and the decision logic
--run        the registered analysis; needs APPROVED.txt; refuses to overwrite out/"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

R = Path(__file__).resolve().parent
TASKS = {"imdb": dict(role="primary", min_df=100), "yelp": dict(role="primary", min_df=100),
         "youtube": dict(role="secondary", min_df=20), "sms": dict(role="secondary", min_df=20)}
N_OFF, N_SPLIT, N_BOOT, ALPHA, RIDGE = 100, 200, 200, 0.05, 1e-3
# single-word keywords copied from each task's readme.txt (imdb, yelp); youtube from the LF names and descriptions
KW = {
 "imdb": "masterpiece outstanding perfect great good nice best excellent worthy awesome enjoy positive pleasant wonderful amazing superb fantastic marvellous fabulous bad worst horrible awful terrible crap shit garbage rubbish waste absorbing attractive innovative instructive interesting touching moving boring dull plain rewatch anymore rewind",
 "yelp": "recommend outstanding perfect great good nice best excellent worthy awesome enjoy positive pleasant wonderful amazing bad worst horrible awful terrible nasty shit distasteful dreadful negative happy pleased delighted contented glad thankful satisfied sad annoy disappointed frustrated upset irritated harassed angry pissed friendly patient considerate enthusiastic attentive thoughtful kind caring helpful polite efficient prompt slow offended rude indifferent arrogant cheap reasonable inexpensive economical overpriced expensive costly clean neat quiet comfortable tidy orderly cosy homely noisy mess chaos dirty foul tasty yummy delicious appetizing delectable savoury luscious palatable disgusting gross insipid",
 "youtube": "my subscribe http please song check",
}


def sms_keywords():
    """Every literal word (2+ letters) inside the regular expressions listed in sms/readme.txt."""
    out = set()
    for line in (R / "data/sms/readme.txt").read_text(errors="replace").splitlines():
        p = line.split("\t")
        if len(p) >= 2 and p[0] in ("ham", "spam"):
            rx = re.sub(r"\[\^?[^\]]*\]|\\[a-zA-Z]|\{[^}]*\}", " ", p[1])
            out |= set(re.findall(r"[a-z]{2,}", rx.lower()))
    return out


def tok(s):
    return set(re.findall(r"[a-z]+", s.replace("\\n", " ").lower()))   # the Yelp release keeps literal backslash-n sequences


def majority(L):
    """+1/0 majority vote over non-abstaining LFs; -1 when uncovered or tied."""
    pos, neg = (L == 1).sum(1), (L == 0).sum(1)
    return np.where(pos > neg, 1, np.where(neg > pos, 0, -1))


def load(task, gold):
    d = json.load(open(R / f"data/{task}/train.json"))
    k = sorted(d, key=int)
    f = majority(np.array([d[i]["weak_labels"] for i in k]))
    keep = f >= 0
    toks = [tok(d[i]["data"]["text"]) for i in k]
    toks = [t for t, q in zip(toks, keep) if q]
    kw = sms_keywords() if task == "sms" else set(KW[task].split())
    df = {}
    for t in toks:
        for w in t: df[w] = df.get(w, 0) + 1
    m, n = TASKS[task]["min_df"], len(toks)
    ok = lambda w: m <= df.get(w, 0) <= n - m
    pol = sorted(w for w in kw if ok(w))
    off = [w for w in df if ok(w) and len(w) >= 3 and w not in ENGLISH_STOP_WORDS and not any(q in w for q in kw)]
    off = sorted(off, key=lambda w: (-df[w], w))[:N_OFF]
    words = pol + off
    X = np.array([[w in t for w in words] for t in toks], float)
    X = np.c_[np.ones(n), X]
    y = np.array([d[i]["label"] for i, q in zip(k, keep) if q], float) if gold else None
    return X, y, f[keep].astype(float), words, len(pol), dict(items=len(k), pool=n, policy=len(pol), off=len(off), kw_dropped=sorted(kw - set(pol)))


def sig(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(X, t):
    n = len(X)
    def f(b):
        z = X @ b
        return (np.logaddexp(0, z) - t * z).mean() + RIDGE / 2 * b @ b, X.T @ (sig(z) - t) / n + RIDGE * b
    r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=5000, ftol=1e-13, gtol=1e-8))
    b = r.x; p = sig(X @ b)
    H = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X / n + RIDGE * np.eye(X.shape[1]))
    S = np.cov((X * (p - t)[:, None]).T)
    return b[1:], np.sqrt(np.diag(H @ S @ H / n))[1:]


def signs(b, se, z): return np.where(b - z * se > 0, 1, np.where(b + z * se < 0, -1, 0))


def analyze(X, y, f, words, npol, seed):
    d = len(words); z = norm.ppf(1 - ALPHA / (2 * 2 * d))      # Bonferroni over d features and two label sources
    z95 = norm.ppf(0.975); scale = np.abs(X[:, 1:] - X[:, 1:].mean(0)).mean(0)
    bg, sg = fit(X, y); bf, sf = fit(X, f)
    G, F = signs(bg, sg, z), signs(bf, sf, z)
    rev = np.flatnonzero(G * F == -1)
    rng = np.random.default_rng(seed); n = len(X)
    noise = []
    for _ in range(N_SPLIT):                                     # gold against gold on disjoint halves
        p = rng.permutation(n); a, b = p[: n // 2], p[n // 2:]
        noise.append(int((signs(*fit(X[a], y[a]), z) * signs(*fit(X[b], y[b]), z) == -1).sum()))
    keep = np.zeros(d)
    for _ in range(N_BOOT if len(rev) else 0):
        i = rng.integers(0, n, n); keep += np.sign(fit(X[i], y[i])[0]) * np.sign(fit(X[i], f[i])[0]) == -1
    keep = keep / N_BOOT
    g5, f5 = signs(bg, sg, z95), signs(bf, sf, z95); pol = np.arange(d) < npol
    row = lambda j: dict(word=words[j], policy=bool(pol[j]), gold=[float(bg[j] * scale[j]), float(sg[j] * scale[j])],
                         lf=[float(bf[j] * scale[j]), float(sf[j] * scale[j])], gold_sign=int(G[j]), lf_sign=int(F[j]), boot=float(keep[j]))
    q95 = float(np.quantile(noise, 0.95)); stable = [int(j) for j in rev if keep[j] >= 0.95]
    return dict(d=d, z=float(z), n=n, lf_accuracy=float((f == y).mean()), reversals=len(rev), reversals_policy=int(pol[rev].sum()),
                stable=len(stable), noise_q95=q95, noise_max=int(max(noise)), passed=bool(len(rev) > q95 and len(stable) >= 1),
                reversals_95=int((g5 * f5 == -1).sum()), reversals_95_policy=int((g5 * f5 == -1)[pol].sum()),
                status_change_95=[int((g5 != f5)[pol].sum()), int((g5 != f5)[~pol].sum())], features=[row(j) for j in range(d)])


def selftest():
    rng = np.random.default_rng(1); n = 12000
    X = np.c_[np.ones(n), rng.random((n, 20)) < 0.3].astype(float); b = np.r_[-0.2, np.linspace(-1, 1, 20)]
    y = (rng.random(n) < sig(X @ b)).astype(float); w = [f"w{i}" for i in range(20)]
    global N_SPLIT, N_BOOT
    s, t = N_SPLIT, N_BOOT; N_SPLIT = N_BOOT = 20
    clean = np.where(rng.random(n) < 0.1, 1 - y, y)              # random flips: no reversal expected
    rule = np.where(X[:, 1] == 1, 1.0, y)                        # w0 has a negative gold effect and is always labeled 1
    A, B = analyze(X, y, clean, w, 1, 0), analyze(X, y, rule, w, 1, 0)
    assert A["reversals"] == 0 and not A["passed"], A["reversals"]
    assert B["passed"] and [r["word"] for r in B["features"] if r["gold_sign"] * r["lf_sign"] == -1] == ["w0"]
    cov = []
    for i in range(200):
        r = np.random.default_rng(100 + i); Z = np.c_[np.ones(4000), r.random((4000, 5)) < 0.3].astype(float); c = np.r_[0, 0.8, -0.8, 0.3, 0, 0.1]
        q, e = fit(Z, (r.random(4000) < sig(Z @ c)).astype(float)); cov.append(np.abs(q - c[1:]) <= 1.96 * e)
    print("coverage", np.mean(cov)); assert 0.92 <= np.mean(cov) <= 0.98
    assert tok("ok\\nGreat food") == {"ok", "great", "food"}
    L = np.array([[1, -1, 0], [1, 1, 0], [-1, -1, -1]]); assert list(majority(L)) == [-1, 1, -1]
    N_SPLIT, N_BOOT = s, t; print("selftest OK")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    if m == "--selftest": selftest()
    elif m == "--structure":
        for t in TASKS:
            *_, w, p, info = load(t, gold=False); print(t, {k: v for k, v in info.items() if k != "kw_dropped"}); print("  policy:", w[:p]); print("  off:", w[p:p + 15], "...")
    elif m == "--run":
        assert (R / "APPROVED.txt").read_text().split()[0] == sha(R / "SHA256SUMS"), "manifest not approved"
        for line in (R / "SHA256SUMS").read_text().splitlines():
            h, p = line.split("  "); assert sha(R / p) == h, p
        (R / "out").mkdir()                                       # fails if a run exists
        res = {}
        for i, t in enumerate(TASKS):
            X, y, f, w, p, info = load(t, gold=True); res[t] = dict(role=TASKS[t]["role"], **info, **analyze(X, y, f, w, p, [20261226, i])); print(t, "done", flush=True)
        prim = [t for t in TASKS if TASKS[t]["role"] == "primary"]
        res = dict(branch="PASS" if any(res[t]["passed"] for t in prim) else "NOT_PASS", manifest=sha(R / "SHA256SUMS"), tasks=res)
        (R / "out/summary.json").write_text(json.dumps(res, indent=1)); print(res["branch"])
    else: sys.exit(__doc__)
