"""Aggregate results/raw.csv -> comparison table (md+csv) and the gold-budget figure."""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).parent / "results"
raw = pd.read_csv(R / "raw.csv")
cols = ["recall", "abstain_nz", "abstain", "wrong", "target_wrong", "ci_width", "coverage", "psi_detect", "lambda"]
agg = raw.groupby(["dataset", "method", "n"])[cols].mean().reset_index()
agg.to_csv(R / "summary_all.csv", index=False)

order = ["oracle", "proxy", "mpaa", "mpaa_cleanmaj", "gold_al", "sif", "jst", "ours", "ours_layered"]
keep = agg[(agg.n.isin([0, 100, 400, 1600]) & (agg.method != "oracle")) | (agg.method == "oracle")].copy()
keep = keep[~((keep.n == 0) & keep.method.isin(["gold_al", "sif", "jst"]))]
keep["m"] = keep.method.map(order.index)
keep = keep.sort_values(["dataset", "n", "m"]).drop(columns="m")
keep.to_csv(R / "comparison_table.csv", index=False)
with open(R / "comparison_table.md", "w") as f:
    f.write(keep.to_markdown(index=False, floatfmt=".3f"))

style = {"ours_layered": ("C1", "-D"), "ours": ("C3", "-o"), "gold_al": ("C0", "-s"), "sif": ("C2", "-^"), "jst": ("C4", "-v"),
         "mpaa": ("k", "--"), "mpaa_cleanmaj": ("0.5", ":")}
fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for i, ds in enumerate(["synthetic", "sst2"]):
    for j, met in enumerate(["recall", "abstain_nz", "wrong"]):
        a = ax[i, j]
        for m, (c, ls) in style.items():
            d = agg[(agg.dataset == ds) & (agg.method == m) & (agg.n > 0)]
            if len(d):
                a.plot(d.n, d[met], ls, color=c, label=m, ms=4)
        o = agg[(agg.dataset == ds) & (agg.method == "oracle")][met]
        a.axhline(o.iloc[0], color="C8", lw=1, alpha=.7, label="oracle (full gold)")
        p = agg[(agg.dataset == ds) & (agg.method == "proxy")][met]
        a.axhline(p.iloc[0], color="C7", lw=1, ls="-.", label="proxy only")
        a.set_xscale("log"); a.set_title(f"{ds}: {met}"); a.set_ylim(-0.02, 1.02)
        if i == 1: a.set_xlabel("gold budget n")
ax[0, 0].legend(fontsize=7)
fig.suptitle("Single-source labels (policy P2): direction recall / abstention / wrong-sign rate vs gold budget")
fig.tight_layout(); fig.savefig(R / "gold_budget_curve.png", dpi=150)
print(open(R / "comparison_table.md").read())
