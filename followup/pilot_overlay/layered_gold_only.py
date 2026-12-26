"""Policy layer on both estimators, pilot gold draws (default_rng(1000*n + s), 50 draws per budget).
Non-policy features take the sign of the proxy fit; policy features take the sign of the estimator.
Writes results/layered_gold_only.csv. Needs the 'ours_layered' rows of results/summary_all.csv only for the printed comparison."""
import numpy as np, pandas as pd
import pilot as P

rows = []
for ds in ("synthetic", "sst2"):
    if ds == "synthetic":
        X, y, Pr, _ = P.synthetic(); truth, pol = np.sign(P.THETA).astype(int), P.SYN_TARGET
    else:
        X, y, Pr, _, truth, pol, *_ = P.text()
    pol = np.array(pol); tgt = np.zeros(X.shape[1] - 1, bool); tgt[pol - 1] = True
    proxy = P.signs(*P.mle(X, Pr["P2"]))
    for n in P.BUDGETS[1:]:
        for s in range(P.SEEDS):
            G = np.random.default_rng(1000 * n + s).choice(len(X), n, replace=False)
            d = P.signs(*P.mle(X[G], y[G])); lay = proxy.copy(); lay[pol] = d[pol]
            m = P.metrics(lay, truth, target=tgt)
            rows.append({"dataset": ds, "method": "gold_unif_layered", "n": n, "seed": s, **{k: m[k] for k in ("recall", "wrong", "target_wrong")}})
agg = pd.DataFrame(rows).groupby(["dataset", "method", "n"])[["recall", "wrong", "target_wrong"]].mean().reset_index()
agg.to_csv(P.ROOT / "results" / "layered_gold_only.csv", index=False)
o = pd.read_csv(P.ROOT / "results" / "summary_all.csv"); o = o[(o.method == "ours_layered") & (o.n > 0)]
for name, t in (("gold_unif_layered", agg), ("ours_layered", o)):
    for ds in ("synthetic", "sst2"):
        q = t[(t.dataset == ds) & (t.recall >= 0.90) & (t.wrong <= 0.02)]
        print(name, ds, "smallest n with recall >= 0.90 and wrong <= 0.02:", int(q.n.min()) if len(q) else "none")
print(agg.round(4).to_string())
