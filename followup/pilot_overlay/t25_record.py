"""T2.5 provenance example (PD Sec. 4.2): feature `funny`, single source P2, n=400, 50 gold draws.
Reproduces the record numbers from the same seeds/draws as pilot.py run("sst2", ...). Writes results/t25_funny_record.json.
Attribution scale = coefficient * E|x_j - mu_j| (pilot's linear interventional SHAP)."""
import json
import numpy as np
import pilot as P

X, y, prox, *_rest = P.text()
words = _rest[-3]
j = 1 + words.index("funny")
f, n = prox["P2"], 400
sc = np.abs(X - X.mean(0)).mean(0)[j]
th, thz, ps, psz = [], [], [], []
for s in range(P.SEEDS):
    G = np.random.default_rng(1000 * n + s).choice(len(X), n, replace=False)  # same draw as run(rng0=0)
    t, se, lam, psi, sepsi = P.ppi(X, f, G, y[G])
    th.append(t[j] * sc); thz.append(abs(t[j]) <= P.Z * se[j])
    ps.append(psi[j] * sc); psz.append(abs(psi[j]) <= P.Z * sepsi[j])
mt, mp = float(np.mean(th)), float(np.mean(ps))
rec = {"feature": "funny", "n": n, "draws": P.SEEDS, "theta_mean": mt, "theta_ci_contains_0": float(np.mean(thz)),
       "psi_mean": mp, "psi_ci_excludes_0": 1 - float(np.mean(psz)),
       "annotator_share_of_mean_estimates": abs(mp) / (abs(mt) + abs(mp)), "attribution_scale": float(sc)}
json.dump(rec, open(P.ROOT / "results" / "t25_funny_record.json", "w"), indent=1)
print(rec)
# PD L245 reports these rounded values; fail loudly if the archived pipeline drifts.
assert round(mt, 2) == 0.06 and round(mp, 2) == -0.32 and round(rec["annotator_share_of_mean_estimates"], 2) == 0.83
assert round(rec["theta_ci_contains_0"], 2) == 0.94 and rec["psi_ci_excludes_0"] == 1.0
