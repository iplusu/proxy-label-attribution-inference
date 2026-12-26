"""v3 nonlinear pilot: gradient-boosted trees + marginal (interventional) TreeSHAP, signed target
    T_j(f) = E_ev[ w_j(X) * phi_j(X; f) ],  w_j(X) = sign(X_j - E_pool X_j)
(for a linear logit this reduces to the pilot's beta_j * E|X_j - mu_j| on the probability-free scale).

Shapley values are linear in the model output, so for f_hat = f_proxy + g (g fit on gold residuals)
    T(f_hat) = T(f_proxy) + T(g).
Methods per gold draw G (same G for both, paired):
  ours_gbt   residual rectifier: cross-fitted proxy GBT on the pool + GBT on gold residuals y - f_proxy_oof;
             95% percentile bootstrap CI over G (B resamples); declare sign if CI excludes 0.
  gold_gbt   gold-only GBT on G, same bootstrap CI.
  proxy_gbt  n=0, proxy GBT on the pool, bootstrap CI over the pool.
Truth: synthetic = exact interventional Shapley of the true sigmoid(X theta) (sign = sign(theta));
       SST-2 = gold GBT on the corrected reference set (no LLM-requested id/text), bootstrap CI sign.
ponytail: lambda fixed at 1 (no power tuning) and proxy-side variance ignored (N=8,000 >> n);
          upgrade = cross-fitted PPI++ influence-function intervals (T2.1).
"""
import os, sys, json, itertools, math
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np, pandas as pd
import multiprocessing as mp

ROOT = Path(__file__).parent
BUDGETS = [100, 200, 400, 800, 1600]
SEEDS, B, B_REF = 20, 40, 50
N_EV, N_BG = 500, 100


def learner():
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=0)


def T(model, bg, ev, w):
    import shap
    phi = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional").shap_values(ev, check_additivity=False)
    return (w * phi).mean(0)


def fitT(X, t, bg, ev, w):
    return T(learner().fit(X, t), bg, ev, w)


def boot(X, t, bg, ev, w, rng, reps, base=None):
    pts = np.array([fitT(X[i], t[i], bg, ev, w) for i in (rng.integers(0, len(X), len(X)) for _ in range(reps))])
    if base is not None:
        pts = pts + base
    return np.percentile(pts, 2.5, 0), np.percentile(pts, 97.5, 0)


def decide(lo, hi):
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def exact_shapley_T(f, bg, ev, w):
    """Exact interventional Shapley for small d (synthetic truth)."""
    d = ev.shape[1]
    phi = np.zeros_like(ev)
    for j in range(d):
        rest = [k for k in range(d) if k != j]
        for r in range(d):
            for S in itertools.combinations(rest, r):
                wt = math.factorial(r) * math.factorial(d - r - 1) / math.factorial(d)
                def v(cols):
                    Z = np.repeat(bg[None], len(ev), 0).copy()  # ev x bg x d
                    Z[:, :, cols] = ev[:, None, cols]
                    return f(Z).mean(1)
                phi[:, j] += wt * (v(list(S) + [j]) - v(list(S)))
    return (w * phi).mean(0)


def task(args):
    ds, n, s, D = args
    X, y, f, oof, Tp, bg, ev, w, truth, tval, pol = (D[k] for k in ["X", "y", "f", "oof", "Tp", "bg", "ev", "w", "truth", "tval", "pol"])
    rng = np.random.default_rng(1000 * n + s)
    G = rng.choice(len(X), n, replace=False)
    out = []
    for m, (t, base) in {"ours_gbt": (y[G] - oof[G], Tp), "gold_gbt": (y[G], None)}.items():
        pt = fitT(X[G], t, bg, ev, w) + (0 if base is None else base)
        lo, hi = boot(X[G], t, bg, ev, w, np.random.default_rng(s), B, base)
        out.append(dict(dataset=ds, method=m, n=n, seed=s, **metrics(decide(lo, hi), truth, lo, hi, tval, pol), point=json.dumps(pt.round(5).tolist())))
    return out


def metrics(dec, truth, lo, hi, tval, pol):
    nz = truth != 0
    tgt = np.zeros(len(truth), bool); tgt[pol] = True
    return {"recall": np.mean(dec[nz] == truth[nz]), "abstain_nz": np.mean(dec[nz] == 0), "abstain": np.mean(dec == 0),
            "wrong": np.mean((dec != 0) & (dec != truth)), "target_wrong": np.mean((dec[tgt] != 0) & (dec[tgt] != truth[tgt])),
            "coverage": np.mean((lo <= tval) & (tval <= hi)), "ci_width": np.mean(hi - lo)}


def prep(ds):
    sys.path.insert(0, str(ROOT))
    import pilot
    if ds == "synthetic":
        X1, y, P, _ = pilot.synthetic()
        X, f, pol = X1[:, 1:], P["P2"], [j - 1 for j in pilot.SYN_TARGET]
    else:
        X1, y, P, *_rest = pilot.text()
        X, f = X1[:, 1:], P["P2"]
        pol = [j - 1 for j in _rest[2]]  # policy feature idx (1-based incl. intercept)
    r = np.random.default_rng(7)
    ev, bg = X[r.choice(len(X), N_EV, replace=False)], X[r.choice(len(X), N_BG, replace=False)]
    w = np.sign(ev - X.mean(0))
    # cross-fitted proxy model
    half = np.random.default_rng(3).permutation(len(X)) < len(X) // 2
    mA, mB = learner().fit(X[half], f[half]), learner().fit(X[~half], f[~half])
    oof = np.where(half, mB.predict(X), mA.predict(X))
    Tp = (T(mA, bg, ev, w) + T(mB, bg, ev, w)) / 2
    if ds == "synthetic":
        th = pilot.THETA
        tval = exact_shapley_T(lambda Z: 1 / (1 + np.exp(-(th[0] + Z @ th[1:]))), bg, ev, w)
        truth = np.sign(th[1:]).astype(int)
        assert (np.sign(tval.round(6)) == truth).all(), (tval, truth)
    else:
        Xr, yr = pilot.text.ref
        Xr = Xr[:, 1:]
        tval = fitT(Xr, yr, bg, ev, w)
        lo, hi = boot(Xr, yr, bg, ev, w, np.random.default_rng(11), B_REF)
        truth = decide(lo, hi)
    return dict(X=X, y=y, f=f, oof=oof, Tp=Tp, bg=bg, ev=ev, w=w, truth=truth, tval=tval, pol=pol)


def selftest():
    """Rectifier must recover x2's negative sign that the proxy GBT flips (synthetic, n=800)."""
    D = prep("synthetic")
    rows = task(("synthetic", 800, 0, D))
    assert D["Tp"][1] > 0 and D["tval"][1] < 0, "proxy GBT should flip x2"
    ours = rows[0]
    print("selftest", ours["recall"], ours["wrong"], ours["coverage"])
    assert ours["recall"] >= 0.8 and ours["wrong"] <= 0.25


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    out = ROOT / "results"
    rows, meta = [], {}
    for ds in ["synthetic", "sst2"]:
        part = out / f"gbt_raw_{ds}.csv"
        if part.exists():  # resume: dataset already finished
            rows += pd.read_csv(part).to_dict("records"); meta[ds] = json.load(open(out / f"gbt_meta_{ds}.json")); continue
        D = prep(ds)
        lo, hi = boot(D["X"], D["f"], D["bg"], D["ev"], D["w"], np.random.default_rng(5), 20)
        rows.append(dict(dataset=ds, method="proxy_gbt", n=0, seed=0, **metrics(decide(lo, hi), D["truth"], lo, hi, D["tval"], D["pol"])))
        meta[ds] = {"truth_sign": D["truth"].tolist(), "T_true": D["tval"].round(5).tolist(), "T_proxy": D["Tp"].round(5).tolist()}
        with mp.get_context("spawn").Pool(30) as p:
            for r in p.imap_unordered(task, [(ds, n, s, D) for n in BUDGETS for s in range(SEEDS)]):
                rows += r
        pd.DataFrame([r for r in rows if r["dataset"] == ds]).to_csv(part, index=False)
        json.dump(meta[ds], open(out / f"gbt_meta_{ds}.json", "w"))
        print(ds, "done", flush=True)
    pd.DataFrame(rows).to_csv(out / "gbt_raw.csv", index=False)
    json.dump(meta, open(out / "gbt_meta.json", "w"), indent=1)
    agg = pd.DataFrame(rows).groupby(["dataset", "method", "n"])[["recall", "abstain_nz", "wrong", "target_wrong", "coverage", "ci_width"]].mean()
    agg.to_csv(out / "gbt_summary.csv")
    print(agg.round(3).to_string())
