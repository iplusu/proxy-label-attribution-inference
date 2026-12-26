"""Option X part 2 (H4 baseline, R1 m2): uniform gold-only logistic baseline for the linear pilot.
Same gold draws G as pilot.run (rng = default_rng(1000*n + s)), plain MLE + sandwich CI on G only.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import pilot as P  # noqa: E402


def rows_for(name, X, y, truth, beta_true, pol):
    tgt = np.zeros(X.shape[1] - 1, bool); tgt[np.array(pol) - 1] = True
    out = []
    for n in P.BUDGETS[1:]:
        for s in range(P.SEEDS):
            G = np.random.default_rng(1000 * n + s).choice(len(X), n, replace=False)
            th, se = P.mle(X[G], y[G])
            out.append({"dataset": name, "method": "gold_unif", "n": n, "seed": s,
                        **P.metrics(P.signs(th, se), truth, se, th, beta_true, tgt)})
    return out


if __name__ == "__main__":
    X, y, _, _ = P.synthetic()
    rows = rows_for("synthetic", X, y, np.sign(P.THETA).astype(int), P.THETA, P.SYN_TARGET)
    Xt, yt, _, bt, truth_t, pol, *_ = P.text()
    rows += rows_for("sst2", Xt, yt, truth_t, bt, pol)
    out = HERE / "results"; out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out / "linear_gold_unif_raw.csv", index=False)
    v3 = pd.read_csv(HERE.parent / "results" / "summary_all.csv")
    agg = df.groupby(["dataset", "method", "n"])[["recall", "abstain_nz", "wrong", "target_wrong", "coverage", "ci_width"]].mean().reset_index()
    agg.to_csv(out / "linear_gold_unif_summary.csv", index=False)
    cmp = pd.concat([agg, v3[v3.method.isin(["ours", "ours_layered", "gold_al"]) & (v3.n > 0)]])
    print(cmp.pivot_table(index=["dataset", "n"], columns="method", values=["recall", "wrong"]).round(3).to_string())
