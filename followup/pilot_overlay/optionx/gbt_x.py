"""Option X (U2=B, 2026-12-10): power-tuned cross-fitted GBT rectifier vs uniform gold-only GBT.

Same pool, proxy (cross-fitted, gbt.prep), gold draws G and bootstrap indices as ../gbt.py, so
lambda=0 reproduces gold_gbt and lambda=1 reproduces ours_gbt of the v3 pilot (asserted).
  T_j(lambda) = lambda * Tp_j + T_j(g_lambda),   g_lambda = GBT fit on y_G - lambda * oof_G
  ours_pt : per feature j, lambda_j in LAMS minimizing the bootstrap variance of T_j(lambda)
            (PPI++ power tuning on the attribution scale); CI = percentile CI of that lambda.
ponytail: lambda chosen on the same bootstrap that gives the CI (selection optimism ignored);
          upgrade = choose lambda on a held-out half of G (cross-fitted tuning).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import gbt  # noqa: E402  (reuses learner/T/fitT/decide/metrics/prep and BUDGETS/SEEDS/B)

LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]


def task(args):
    ds, n, s, D = args
    X, y, oof, Tp, bg, ev, w = (D[k] for k in ["X", "y", "oof", "Tp", "bg", "ev", "w"])
    G = np.random.default_rng(1000 * n + s).choice(len(X), n, replace=False)
    rng = np.random.default_rng(s)
    idx = [rng.integers(0, n, n) for _ in range(gbt.B)]  # identical to gbt.boot's draws
    pts, boots = [], []
    for lam in LAMS:
        t = y[G] - lam * oof[G]
        pts.append(gbt.fitT(X[G], t, bg, ev, w) + lam * Tp)
        boots.append(np.array([gbt.fitT(X[G][i], t[i], bg, ev, w) for i in idx]) + lam * Tp)
    boots = np.array(boots)                       # lam x B x d
    lo, hi = np.percentile(boots, 2.5, 1), np.percentile(boots, 97.5, 1)  # lam x d
    pick = boots.var(1).argmin(0)                 # per-feature lambda index
    d = np.arange(boots.shape[2])
    out = []
    for m, (l, h, p) in {"gold_gbt": (lo[0], hi[0], pts[0]), "ours_gbt": (lo[-1], hi[-1], pts[-1]),
                         "ours_pt": (lo[pick, d], hi[pick, d], np.array(pts)[pick, d])}.items():
        out.append(dict(dataset=ds, method=m, n=n, seed=s,
                        **gbt.metrics(gbt.decide(l, h), D["truth"], l, h, D["tval"], D["pol"]),
                        point=json.dumps(p.round(5).tolist()),
                        lam=json.dumps([LAMS[k] for k in pick]) if m == "ours_pt" else None))
    return out


def check_repro(rows):
    """lambda in {0,1} must reproduce the v3 pilot's gold_gbt / ours_gbt rows exactly."""
    v3 = pd.read_csv(HERE.parent / "results" / "gbt_raw.csv")
    new = pd.DataFrame(rows)
    k = ["dataset", "method", "n", "seed"]
    m = new[new.method != "ours_pt"].merge(v3, on=k, suffixes=("", "_v3"))
    assert len(m) == len(new[new.method != "ours_pt"]), "missing v3 rows"
    for c in ["recall", "wrong", "coverage", "ci_width"]:
        assert np.allclose(m[c], m[c + "_v3"], atol=1e-9), c
    return len(m)


if __name__ == "__main__":
    out = HERE / "results"; out.mkdir(exist_ok=True)
    smoke = "--smoke" in sys.argv
    rows = []
    for ds in ["synthetic", "sst2"]:
        part = out / f"x_raw_{ds}.csv"
        if part.exists() and not smoke:
            rows += pd.read_csv(part).to_dict("records"); continue
        D = gbt.prep(ds)
        jobs = [(ds, n, s, D) for n in gbt.BUDGETS for s in range(gbt.SEEDS)]
        if smoke:
            jobs = [(ds, 400, 0, D)]
        with mp.get_context("spawn").Pool(int(sys.argv[1]) if sys.argv[1:2] and sys.argv[1].isdigit() else 20) as p:
            r = [x for chunk in p.imap_unordered(task, jobs) for x in chunk]
        rows += r
        if not smoke:
            pd.DataFrame(r).to_csv(part, index=False)
        print(ds, "done", flush=True)
    print("repro rows matched v3:", check_repro(rows), flush=True)
    if smoke:
        print(pd.DataFrame(rows)[["dataset", "method", "recall", "wrong", "coverage", "lam"]].to_string()); sys.exit()
    df = pd.DataFrame(rows)
    df.to_csv(out / "x_raw.csv", index=False)
    agg = df.groupby(["dataset", "method", "n"])[["recall", "abstain_nz", "wrong", "target_wrong", "coverage", "ci_width"]].mean()
    agg.to_csv(out / "x_summary.csv")
    lam = df[df.method == "ours_pt"].assign(lam_mean=lambda d: d.lam.map(lambda s: np.mean(json.loads(s))))
    lam.groupby(["dataset", "n"]).lam_mean.mean().to_csv(out / "x_lambda.csv")
    print(agg.round(3).to_string())
    print(lam.groupby(["dataset", "n"]).lam_mean.mean().round(3).to_string())
