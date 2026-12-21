"""Enrollment-planning power/attrition simulation for the planned Study 1. No human data.

Trial-level model (standardized latent F1 scale):
  Y_pt = b0 + u_p + v_t + (beta + s_p) * D_pt + e_pt,
  u_p ~ N(0, sp^2), v_t ~ N(0, st^2), s_p ~ N(0, ss^2), e_pt ~ N(0, 1),
with D_pt = 1 for the decomposed display. Each participant follows one of the 4 counterbalanced
sequences of hcc_proto.make_template() (12 trials, 6 per display, each task once).
Effect: beta = effect * trial SD (effect in {0.2, 0.3, 0.4}; 0.4 is the planning target), trial SD = sqrt(sp^2 + st^2 + ss^2 + 1) (conservative: all
variance components count toward the SD).
Attrition: each enrolled participant independently fails to complete with probability a; the
analysis uses completers. Test: participant-level paired contrast (mean decomposed - mean
signed), two-sided t-test at alpha = 0.025 (Bonferroni over the primary and secondary display
contrasts). This is the planning analysis; Study 1 itself uses the mixed-effects model described in the proposal.

Run: /usr/bin/python3 power_sim.py --out build/power.json
"""
import argparse, json, hashlib
import numpy as np
from scipy import stats
import hcc_proto as H

SEED = 20261221
REPS = 2000
ALPHA = 0.025
EFFECTS_SD = [0.2, 0.3, 0.4]   # 0.4 = planning target; smaller values show the sensitivity curve
SCENARIOS = {"low": (0.3, 0.3, 0.1), "mid": (0.5, 0.5, 0.2), "high": (0.7, 0.7, 0.3)}
ENROLL = [50, 60, 70, 80]
ATTRITION = [0.0, 0.1, 0.2, 0.3]


def design_matrix():
    tmpl = H.make_template()
    D = np.zeros((4, 12)); T = np.zeros((4, 12), dtype=int)
    for g, sq in enumerate(tmpl["sequences"]):
        for i, tr in enumerate(sq["trials"]):
            D[g, i] = tr["display"] == "decomposed"; T[g, i] = tr["task"]
    return D, T


def power(n_enroll, a, sp, st, ss, rng, effect, reps=REPS):
    D, T = design_matrix()
    sd = np.sqrt(sp**2 + st**2 + ss**2 + 1.0)
    beta = effect * sd
    rej = 0; ncomp = []
    for _ in range(reps):
        seq = np.arange(n_enroll) % 4
        keep = rng.random(n_enroll) >= a
        seq = seq[keep]; n = seq.size; ncomp.append(n)
        if n < 3:
            continue
        v = rng.normal(0, st, 12)
        u = rng.normal(0, sp, n)[:, None]; s = rng.normal(0, ss, n)[:, None]
        Dp, Tp = D[seq], T[seq]
        Y = u + v[Tp] + (beta + s) * Dp + rng.normal(0, 1, (n, 12))
        diff = (Y * Dp).sum(1) / 6 - (Y * (1 - Dp)).sum(1) / 6
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(n))
        rej += 2 * stats.t.sf(abs(t), n - 1) < ALPHA
    return rej / reps, float(np.mean(ncomp))


def main(out):
    rng = np.random.default_rng(SEED)
    rows = []
    for eff in EFFECTS_SD:
      for name, (sp, st, ss) in SCENARIOS.items():
        for ne in ENROLL:
            for a in ATTRITION:
                pw, nc = power(ne, a, sp, st, ss, rng, eff)
                rows.append({"effect_trial_sd": eff, "scenario": name, "sd_participant": sp, "sd_task": st, "sd_slope": ss,
                             "enrolled": ne, "attrition": a, "mean_completers": round(nc, 2),
                             "power": round(pw, 4)})
    res = {"seed": SEED, "reps": REPS, "alpha": ALPHA, "effects_trial_sd": EFFECTS_SD,
           "test": "participant-level paired t on (decomposed - signed) means, completers only",
           "rows": rows}
    b = (json.dumps(res, indent=1, sort_keys=True) + "\n").encode()
    with open(out, "wb") as fh:
        fh.write(b)
    return hashlib.sha256(b).hexdigest(), rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="build/power.json")
    h, rows = main(ap.parse_args().out)
    print(h)
    for r in rows:
        print(r["effect_trial_sd"], r["scenario"], r["enrolled"], r["attrition"], r["mean_completers"], r["power"])
