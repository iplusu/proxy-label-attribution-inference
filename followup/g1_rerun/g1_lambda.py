"""G1 rerun: shared-weight vs cross-fitted feature-specific PPI++ weights on the SST-2 pilot.
Rules are frozen in PREREG.md. Modes: --synthetic (tests, no SST-2 read) | --run (requires APPROVED.txt).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, json, hashlib, multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
PILOT = Path(os.environ["PILOT_DIR"]); sys.path.insert(0, str(PILOT)); sys.dont_write_bytecode = True
import pilot as P

BUDGETS, DRAWS, K, MIN_SUPPORT = [400, 1600], 200, 5, 5
SEED = 20261226


def crossfit(X, f, G, yG, th0, rng, force_lam=None):
    """One-step PPI++ at anchor th0 with feature-specific weights chosen on out-of-fold gold.
    lam_j = Cov(psi_y, psi_f)/Var(psi_f), the minimiser of the overlap-aware variance, clipped to [0,1]."""
    N, n, d = len(X), len(G), X.shape[1]
    Hi = np.linalg.inv(P.hess(X, th0))
    U = -(P.score(X, f, th0) + P.RIDGE * th0) @ Hi
    Y = -(P.score(X[G], yG, th0) + P.RIDGE * th0) @ Hi
    F = U[G]
    fold = rng.permutation(n) % K
    lam = np.zeros((K, d))
    for k in range(K):
        o = fold != k
        a, b = Y[o] - Y[o].mean(0), F[o] - F[o].mean(0)
        v = (b * b).sum(0)
        lam[k] = np.clip(np.divide((a * b).sum(0), v, out=np.zeros(d), where=v > 1e-12), 0, 1)
    if force_lam is not None:
        lam[:] = force_lam
    z = Y - lam[fold] * F
    lb = lam[fold].mean(0)
    est = th0 + z.mean(0) + lb * U.mean(0)
    zc, Fc = z - z.mean(0), F - F.mean(0)
    var = zc.var(0, ddof=1) / n + lb**2 * U.var(0, ddof=1) / N + 2 * lb * (zc * Fc).sum(0) / (n - 1) / N
    return est, np.sqrt(np.clip(var, 1e-18, None)), lam, fold


def score_arm(dec, th, se, truth, beta, pol):
    t = truth[1:]; dc = dec[1:]; nz = t != 0
    p = np.zeros(len(t), bool); p[np.array(pol) - 1] = True
    r = {"pol_recall": np.mean(dc[p & nz] == t[p & nz]), "pol_wrong": np.mean((dc[p] != 0) & (dc[p] != t[p])),
         "recall": np.mean(dc[nz] == t[nz]), "wrong": np.mean((dc != 0) & (dc != t)), "abstain_nz": np.mean(dc[nz] == 0)}
    if th is not None:
        c = np.abs(th[1:] - beta[1:]) <= P.Z * se[1:]
        r |= {"coverage": np.mean(c), "pol_coverage": np.mean(c[p])}
    return {k: float(v) for k, v in r.items()}


def one(args):
    X, y, f, truth, beta, pol, n, s = args
    G = np.random.default_rng([SEED, n, s]).choice(len(X), n, replace=False)
    ths, ses, lam, *_ = P.ppi(X, f, G, y[G])
    thg, seg = P.mle(X[G], y[G])
    thc, sec, L, _ = crossfit(X, f, G, y[G], ths, np.random.default_rng([SEED, n, s, 1]))
    thp, sep = P.mle(X, f)
    sup = np.r_[True, (X[G][:, 1:] != 0).sum(0) >= MIN_SUPPORT]
    rows = []
    for m, th, se in (("shared", ths, ses), ("crossfit", thc, sec), ("gold_only", thg, seg)):
        dec = P.signs(th, se)
        rows.append({"n": n, "draw": s, "method": m, "rule": "primary", **score_arm(dec, th, se, truth, beta, pol)})
        rows.append({"n": n, "draw": s, "method": m, "rule": "support5", **score_arm(np.where(sup, dec, 0), None, None, truth, beta, pol)})
        lay = P.signs(thp, sep); lay[pol] = dec[pol]
        rows.append({"n": n, "draw": s, "method": m, "rule": "layered", **score_arm(lay, None, None, truth, beta, pol)})
    return rows


def summarize(rows, reps=10000):
    ds = sorted({r["draw"] for r in rows}); out = {}
    for rule in ("primary", "support5", "layered"):
        for n in sorted({r["n"] for r in rows}):
            A = {m: {r["draw"]: r for r in rows if r["rule"] == rule and r["n"] == n and r["method"] == m} for m in ("shared", "crossfit", "gold_only")}
            for m in A:
                assert len(A[m]) == len(ds)
                out[f"{rule}|{n}|{m}"] = {k: float(np.mean([A[m][d][k] for d in ds])) for k in A[m][ds[0]] if k not in ("n", "draw", "method", "rule")}
            idx = np.random.default_rng([SEED, n, DRAWS, 2]).integers(0, len(ds), (reps, len(ds)))
            for ref in ("shared", "gold_only"):
                for k in ("pol_recall", "pol_wrong", "wrong"):
                    x = np.array([A["crossfit"][d][k] - A[ref][d][k] for d in ds])
                    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
                    out[f"{rule}|{n}|diff_crossfit_minus_{ref}|{k}"] = [float(x.mean()), float(lo), float(hi)]
    return out


def branch(s):
    """PREREG section 5: PASS needs every condition at both budgets."""
    c = {}
    for n in BUDGETS:
        c[f"{n}:recall_gain_vs_shared"] = s[f"primary|{n}|diff_crossfit_minus_shared|pol_recall"][1] > 0
        c[f"{n}:recall_noninferior_gold"] = s[f"primary|{n}|diff_crossfit_minus_gold_only|pol_recall"][1] > -0.05
        c[f"{n}:policy_wrong_noninferior_gold"] = s[f"primary|{n}|diff_crossfit_minus_gold_only|pol_wrong"][2] < 0.02
        c[f"{n}:overall_wrong_le_0.02"] = s[f"primary|{n}|crossfit"]["wrong"] <= 0.02
    return ("PASS" if all(c.values()) else "NOT_PASS"), c


def tests():
    X, y, Pr, _ = P.synthetic(N=8000, seed=101); f = Pr["P2"]
    G = np.random.default_rng(5).choice(len(X), 400, replace=False)
    thg, seg = P.mle(X[G], y[G])
    # T1: weight 0 at the gold-only anchor. Hessian uses pool X here and gold X in mle, so compare the estimate exactly, SE loosely.
    e, s, *_ = crossfit(X, f, G, y[G], thg, np.random.default_rng(1), force_lam=0.0)
    assert np.allclose(e, thg, atol=1e-3), np.abs(e - thg).max()
    assert np.all(np.abs(s / seg - 1) < 0.15), s / seg
    # T2: fold weights ignore that fold's gold labels
    ths = P.ppi(X, f, G, y[G])[0]
    _, _, L, fold = crossfit(X, f, G, y[G], ths, np.random.default_rng(1))
    y2 = y[G].copy(); y2[fold == 0] = 1 - y2[fold == 0]
    _, _, L2, _ = crossfit(X, f, G, y2, ths, np.random.default_rng(1))
    assert np.array_equal(L[0], L2[0]) and not np.array_equal(L[1], L2[1])
    # T3: perfect annotator -> weights 1, SE close to full-pool SE
    e, s, L, _ = crossfit(X, y, G, y[G], P.ppi(X, y, G, y[G])[0], np.random.default_rng(1))
    assert np.allclose(L, 1) and np.all(s < 1.05 * P.mle(X, y)[1])
    # T4: known-truth coverage over fresh pools
    with mp.get_context("spawn").Pool(16) as pool:
        c = np.array(pool.map(cov_one, range(200)))
    print("synthetic coverage by feature (crossfit)", c.mean(0).round(3), "mean", c.mean().round(4), flush=True)
    assert c.mean() >= 0.93
    print("ALL TESTS PASS")


def cov_one(s):
    X, y, Pr, _ = P.synthetic(N=8000, seed=5000 + s); f = Pr["P2"]
    G = np.random.default_rng(s).choice(len(X), 800, replace=False)
    e, se, *_ = crossfit(X, f, G, y[G], P.ppi(X, f, G, y[G])[0], np.random.default_rng([s, 1]))
    return np.abs(e[1:] - P.THETA[1:]) <= P.Z * se[1:]


def main():
    man = (HERE / "SHA256SUMS").read_text()
    for l in man.splitlines():
        h, name = l.split(maxsplit=1); q = Path(name.replace("PILOT/", str(PILOT) + "/")) if name.startswith("PILOT/") else HERE / name
        assert hashlib.sha256(q.read_bytes()).hexdigest() == h, name
    assert hashlib.sha256(man.encode()).hexdigest() == (HERE / "APPROVED.txt").read_text().split()[0], "manifest not approved"
    out = HERE / "out"; out.mkdir()  # refuses to overwrite
    X, y, Pr, beta, truth, pol, *_ = P.text(); f = Pr["P2"]
    jobs = [(X, y, f, truth, beta, pol, n, s) for n in BUDGETS for s in range(DRAWS)]
    with mp.get_context("spawn").Pool(16) as pool:
        rows = [r for rr in pool.imap(one, jobs, chunksize=4) for r in rr]
    assert len(rows) == len(BUDGETS) * DRAWS * 9
    with open(out / "raw.jsonl", "w") as g:
        g.writelines(json.dumps(r) + "\n" for r in rows)
    s = summarize(rows); b, c = branch(s)
    json.dump({"branch": b, "conditions": c, "summary": s}, open(out / "summary.json", "w"), indent=1)
    print("done", b)


if __name__ == "__main__":
    tests() if "--synthetic" in sys.argv else main() if "--run" in sys.argv else sys.exit("mode?")
