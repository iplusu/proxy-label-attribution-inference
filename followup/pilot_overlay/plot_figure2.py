"""Redraw gold_budget_curve.png from the public pilot's raw.csv with reader-facing labels. Data unchanged."""
import sys, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = pd.read_csv(sys.argv[1]); g = r.groupby(["dataset", "method", "n"]).mean(numeric_only=True)
M = [("ours_layered","Ours, layered","D","tab:orange"),("ours","Ours, rectifier","o","tab:red"),("gold_al","Gold-only, active learning","s","tab:blue"),
     ("sif","SIF","^","tab:green"),("jst","JST","v","tab:purple")]
H = [("oracle","Oracle (full gold)","-","olive"),("proxy","Proxy only","-.","gray"),("mpaa","MPAA, contaminated majority","--","black"),("mpaa_cleanmaj","MPAA, clean majority",":","tab:cyan")]
fig, ax = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
for i, (d, dn) in enumerate([("synthetic", "Synthetic"), ("sst2", "SST-2")]):
    for j, (c, cn) in enumerate([("recall", "Direction recall"), ("abstain_nz", "Abstention rate, non-null features"), ("wrong", "Wrong-sign rate")]):
        a = ax[i, j]
        for m, l, k, col in M:
            s = g.loc[(d, m)][c]; s = s[s.index > 0]; a.plot(s.index, s, marker=k, color=col, label=l, lw=1.8, ms=5)
        for m, l, ls, col in H:
            if (d, m) in g.index.droplevel(2): a.axhline(g.loc[(d, m)][c].iloc[0], ls=ls, color=col, label=l, lw=1.5)
        a.set_xscale("log"); a.set_xticks([25, 50, 100, 200, 400, 800, 1600], ["25", "50", "100", "200", "400", "800", "1600"]); a.minorticks_off()
        a.set_ylim((-0.02, 0.6) if c == "wrong" else (-0.02, 1.03)); a.set_ylabel(f"{dn}: {cn.lower().split(',')[0]}" if j else f"{dn}: direction recall", fontsize=11); a.grid(alpha=.25)
        if i == 0: a.set_title(cn, fontsize=12)
        if i == 1: a.set_xlabel("Gold budget $n$", fontsize=11)
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, fontsize=10.5, frameon=False)
fig.tight_layout(rect=(0, .085, 1, 1)); fig.savefig(sys.argv[2], dpi=150)
