"""Enrollment-planning simulation for the four-display Study 1 design. No human data.

power_sim.py covers two displays with six trials each. The proposal's Study 1 shows four displays
(standard SHAP, signed, decomposed, decomposed with uncertainty) with three trials each, so this
script repeats the calculation for that design under the same variance model:
  Y_pt = u_p + v_t + (beta + s_p) * [display = decomposed] + e_pt,
  u_p ~ N(0, sp^2), v_t ~ N(0, st^2), s_p ~ N(0, ss^2), e_pt ~ N(0, 1),
  beta = effect * sqrt(sp^2 + st^2 + ss^2 + 1).
Each of 12 tasks is seen once; displays rotate over tasks in a 4-group Latin square.
Test: participant-level paired contrast (decomposed - signed), two-sided t-test at alpha = 0.025.
n is the number of completed participants. Planning values only; the study's own analysis is the
mixed-effects model described in the proposal.

Run: python -B power_sim_4displays.py --out build/power_4displays.json
"""
import argparse, json
import numpy as np
from scipy import stats
from scipy.optimize import brentq

SEED, REPS, ALPHA = 20270101, 40000, 0.025
SCENARIOS = {"low": (0.3, 0.3, 0.1), "mid": (0.5, 0.5, 0.2), "high": (0.7, 0.7, 0.3)}  # as in power_sim.py


def simulate(n, effect, sp, st, ss, rng, reps=REPS, chunk=4000):
    beta = effect * np.sqrt(sp**2 + st**2 + ss**2 + 1)
    disp = (np.arange(12)[None] + np.arange(n)[:, None]) % 4  # 0 = signed, 1 = decomposed
    c = ((disp == 1).astype(float) - (disp == 0)) / 3
    crit, rej, dz = stats.t.ppf(1 - ALPHA / 2, n - 1), 0, []
    for _ in range(reps // chunk):
        y = (rng.normal(0, sp, (chunk, n, 1)) + rng.normal(0, st, (chunk, 1, 12)) + rng.normal(0, 1, (chunk, n, 12))
             + (beta + rng.normal(0, ss, (chunk, n, 1))) * (disp == 1))
        d = (y * c).sum(2)
        r = d.mean(1) / d.std(1, ddof=1)
        rej += (np.abs(r) * np.sqrt(n) > crit).sum(); dz.append(r.mean())
    return round(float(rej / reps), 4), round(float(np.mean(dz)), 3)


def t_power(n, dz, alpha):
    c, nc = stats.t.ppf(1 - alpha / 2, n - 1), dz * np.sqrt(n)
    return float(stats.nct.sf(c, n - 1, nc) + stats.nct.cdf(-c, n - 1, nc))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="build/power_4displays.json"); a = ap.parse_args()
    rng, rows = np.random.default_rng(SEED), []
    for n in (50, 55):
        for eff in (0.3, 0.35, 0.4):
            for name, v in SCENARIOS.items():
                p, dz = simulate(n, eff, *v, rng)
                rows.append({"completed": n, "effect_trial_sd": eff, "scenario": name, "power": p, "mean_dz": dz})
    ref = {"study1_n50_dz_for_80pct": round(brentq(lambda d: t_power(50, d, ALPHA) - 0.8, 0.1, 1), 3),
           "study2_n80_dz0.40_alpha0.05": round(t_power(80, 0.4, 0.05), 3)}
    res = {"seed": SEED, "reps": REPS, "alpha": ALPHA, "trials_per_display": 3, "displays": 4, "noncentral_t": ref, "rows": rows}
    with open(a.out, "w") as f:
        f.write(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(ref)); [print(r) for r in rows]


if __name__ == "__main__":
    main()
