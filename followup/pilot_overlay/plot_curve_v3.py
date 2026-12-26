"""Re-render gold_budget_curve.png from pilot/results/summary_all.csv (same data and series as report.py).
Change vs. report.py: one shared legend outside the panel grid (below), larger legend font."""
import sys
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = Path(sys.argv[1]), Path(sys.argv[2])
agg = pd.read_csv(src)
style = {"ours_layered": ("C1", "-D"), "ours": ("C3", "-o"), "gold_al": ("C0", "-s"), "sif": ("C2", "-^"), "jst": ("C4", "-v"),
         "mpaa": ("k", "--"), "mpaa_cleanmaj": ("0.5", ":")}
fig, ax = plt.subplots(2, 3, figsize=(13, 7.0), sharex=True)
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
h, l = ax[0, 0].get_legend_handles_labels()
fig.suptitle("Single-source labels (policy P2): direction recall / abstention / wrong-sign rate vs gold budget")
fig.legend(h, l, loc="lower center", ncol=5, fontsize=12, frameon=False, handlelength=2.6, columnspacing=1.6,
           markerscale=1.3, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.085, 1, 1))
fig.savefig(out, dpi=150)
print("ok", out)
