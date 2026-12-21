"""HCC prototype for the planned Study 1 (decomposed vs. signed displays). No human-subject data.

Builds, from a fixed seed:
  * 12 synthetic known-truth audit tasks (10-15 features each) with world effect theta_j,
    annotator component psi_j, interval half-widths, guideline (policy) flags, and
    feature-defined gold strata for the allocation question;
  * two matched displays per task: `signed` (the matched signed attribution phi = theta + psi
    with its interval) and `decomposed` (theta and psi as adjacent segments with intervals).
    Features, ordering, policy text and response controls are identical; only the
    decomposition differs (the primary contrast of Study 1);
  * a counterbalanced 12-trial template (4 sequences; each participant sees each task once,
    6 trials per display; across sequences each task appears equally often in each display);
  * scoring rules: flagging F1 against a frozen minimum |psi| (PSI_MIN), allocation regret
    of a 200-label budget under a fixed utility and cost, Brier score of stated confidence,
    and a prespecified empty-response rule.

Run:  /usr/bin/python3 hcc_proto.py --out build/   (writes tasks.json, displays.json,
      trial_template.json, scoring_spec.json, example_signed.png, example_decomposed.png)
"""
import argparse, json, os, hashlib
import numpy as np

SEED = 20261220
N_TASKS = 12
PSI_MIN = 0.10          # frozen minimum |psi| defining an annotator-driven feature
BUDGET = 200            # gold labels per allocation question
N_STRATA = 4
DISPLAYS = ("signed", "decomposed")
POLICY_TEXT = ("The annotation guideline instructs labelers to mark an item positive when "
               "any of the highlighted cues is present.")
RESPONSE_CONTROLS = {
    "flag": "checkbox per feature: 'this attribution reflects the annotation process'",
    "confidence": "slider 0-100: probability that each flag you made is correct",
    "allocation": f"integer inputs per stratum, summing to {BUDGET}",
}


def _r(x, k=4):
    return float(round(float(x), k))


def make_tasks(seed=SEED):
    rng = np.random.default_rng(seed)
    tasks = []
    for t in range(N_TASKS):
        K = int(rng.integers(10, 16))
        m = int(rng.integers(2, 5))                      # annotator-driven features (>=2)
        ann = set(rng.choice(K, size=m, replace=False).tolist())
        feats = []
        for j in range(K):
            theta = rng.normal(0, 0.3)
            if j in ann:
                psi = rng.choice([-1, 1]) * rng.uniform(0.15, 0.40)
                policy = bool(rng.random() < 0.67)
            else:
                psi = float(np.clip(rng.normal(0, 0.025), -0.05, 0.05))
                policy = bool(rng.random() < 0.15)
            h_th, h_ps = rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.12)
            feats.append({"name": f"t{t:02d}_f{j:02d}", "theta": _r(theta), "psi": _r(psi),
                          "half_theta": _r(h_th), "half_psi": _r(h_ps),
                          "half_phi": _r(np.hypot(h_th, h_ps)), "policy": policy,
                          "stratum": int(j % N_STRATA)})
        # display order: |phi| descending, ties by name (identical in both displays)
        feats.sort(key=lambda f: (-abs(f["theta"] + f["psi"]), f["name"]))
        strata = [{"stratum": s, "weight": _r(rng.uniform(0.5, 2.0)),
                   "sd": _r(rng.uniform(0.3, 1.0)), "n0": int(rng.integers(5, 40)),
                   "cost": 1.0} for s in range(N_STRATA)]
        truth = sorted(f["name"] for f in feats if abs(f["psi"]) >= PSI_MIN)
        assert truth, "every task must have a non-empty truth set"
        tasks.append({"task": t, "features": feats, "strata": strata, "truth_flags": truth})
    return tasks


def make_displays(task):
    order = [f["name"] for f in task["features"]]
    common = {"task": task["task"], "order": order, "policy_text": POLICY_TEXT,
              "policy_marked": [f["name"] for f in task["features"] if f["policy"]],
              "response_controls": RESPONSE_CONTROLS,
              "strata": [s["stratum"] for s in task["strata"]]}
    signed = dict(common, display="signed",
                  rows=[{"name": f["name"], "phi": _r(f["theta"] + f["psi"]),
                         "half_phi": f["half_phi"]} for f in task["features"]])
    decomp = dict(common, display="decomposed",
                  rows=[{"name": f["name"], "theta": f["theta"], "half_theta": f["half_theta"],
                         "psi": f["psi"], "half_psi": f["half_psi"]} for f in task["features"]])
    return {"signed": signed, "decomposed": decomp}


def make_template():
    """4 sequences x 12 trials. Seq g: tasks in forward (g<2) or reverse order; displays
    alternate starting with signed (g even) or decomposed (g odd)."""
    seqs = []
    for g in range(4):
        order = list(range(N_TASKS)) if g < 2 else list(range(N_TASKS))[::-1]
        start = g % 2
        trials = [{"trial": i, "task": t, "display": DISPLAYS[(i + start) % 2]}
                  for i, t in enumerate(order)]
        seqs.append({"sequence": g, "trials": trials})
    return {"n_trials": N_TASKS, "displays": list(DISPLAYS), "sequences": seqs,
            "assignment": "participant k -> sequence k mod 4 (block-randomized)"}


# ---------------------------------------------------------------- scoring
def flag_f1(flags, truth):
    """Prespecified rule: truth is non-empty by construction; an empty response scores 0."""
    flags, truth = set(flags), set(truth)
    assert truth
    if not flags:
        return 0.0
    tp = len(flags & truth)
    if tp == 0:
        return 0.0
    p, r = tp / len(flags), tp / len(truth)
    return 2 * p * r / (p + r)


def alloc_loss(x, strata):
    return float(sum(s["weight"] ** 2 * s["sd"] ** 2 / (s["n0"] + xi) for xi, s in zip(x, strata)))


def optimal_alloc(strata, budget=BUDGET):
    """Greedy unit allocation; optimal because each stratum's loss is convex decreasing."""
    x = [0] * len(strata)
    for _ in range(budget):
        gains = [alloc_loss(x, strata) - alloc_loss(x[:i] + [x[i] + 1] + x[i + 1:], strata)
                 for i in range(len(strata))]
        x[int(np.argmax(gains))] += 1
    return x


def valid_allocation(x, strata, budget=BUDGET):
    """An allocation is valid when it has one entry per stratum, every entry is a non-negative
    integer (bool excluded), and the entries sum to the budget."""
    if not isinstance(x, (list, tuple)) or len(x) != len(strata):
        return False
    if not all(isinstance(xi, (int, np.integer)) and not isinstance(xi, bool) for xi in x):
        return False
    return min(x) >= 0 and sum(x) == budget


def confidence_to_prob(c):
    """Convert the 0-100 confidence slider value to a probability in [0, 1]."""
    if isinstance(c, bool) or not isinstance(c, (int, float, np.integer, np.floating)) or not np.isfinite(c):
        raise ValueError(f"confidence must be a finite number in [0, 100], got {c!r}")
    if not 0 <= c <= 100:
        raise ValueError(f"confidence must be in [0, 100], got {c!r}")
    return float(c) / 100.0


def alloc_regret(x, strata, budget=BUDGET):
    """Relative regret (L(x) - L*) / L*. Invalid allocations (wrong length, non-integer entries,
    negatives, wrong total) score NaN
    and are reported as invalid, not imputed."""
    if not valid_allocation(x, strata, budget):
        return float("nan")
    L_opt = alloc_loss(optimal_alloc(strata, budget), strata)
    return (alloc_loss(x, strata) - L_opt) / L_opt


def brier(flags, confidence, truth):
    """Mean (p - correct)^2 over flagged features, p a probability in [0, 1]; undefined (None) with no flags."""
    if not flags:
        return None
    truth = set(truth)
    return float(np.mean([(confidence - (f in truth)) ** 2 for f in flags]))


def score_trial(task, response):
    return {"f1": flag_f1(response["flags"], task["truth_flags"]),
            "regret": alloc_regret(response["allocation"], task["strata"]),
            "brier": brier(response["flags"], confidence_to_prob(response["confidence"]), task["truth_flags"])}


SCORING_SPEC = {
    "psi_min": PSI_MIN, "budget": BUDGET,
    "primary": "flagging F1 vs features with |psi| >= psi_min; truth sets non-empty by construction; empty response F1 = 0",
    "secondary": ["relative allocation regret (L(x)-L*)/L*, L = sum_s w_s^2 sd_s^2/(n0_s + x_s), unit cost; allocations with wrong length, non-integer or negative entries, or wrong total reported as invalid",
                  "Brier score of stated confidence (0-100 slider divided by 100) over flagged features (undefined with no flags)",
                  "time on trial"],
    "analysis_plan": "mixed-effects model with random intercepts for participant and task and a participant-by-display random slope (Study 1); power_sim.py uses the participant-level paired contrast for enrollment planning",
}


def _render(disp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = disp["rows"][::-1]
    names = [r["name"].split("_")[1] + (" *" if r["name"] in disp["policy_marked"] else "") for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(rows) + 1.2))
    if disp["display"] == "signed":
        v = [r["phi"] for r in rows]; e = [r["half_phi"] for r in rows]
        ax.barh(y, v, xerr=e, color="#888888", height=0.6, capsize=2)
        ax.set_title(f"Task {disp['task']}: signed attribution (95% interval)", fontsize=9)
    else:
        th = [r["theta"] for r in rows]; ps = [r["psi"] for r in rows]
        ax.barh(y - 0.17, th, xerr=[r["half_theta"] for r in rows], height=0.32,
                color="#3b6ea5", capsize=2, label="world (theta)")
        ax.barh(y + 0.17, ps, xerr=[r["half_psi"] for r in rows], height=0.32,
                color="#d08a2e", capsize=2, label="annotator (psi)")
        ax.legend(fontsize=7, loc="lower right")
        ax.set_title(f"Task {disp['task']}: decomposed attribution (95% intervals)", fontsize=9)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("attribution (* = referenced by the annotation guideline)", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150, metadata={"Software": None}); plt.close(fig)


def build(out):
    os.makedirs(out, exist_ok=True)
    tasks = make_tasks()
    displays = [make_displays(t) for t in tasks]
    files = {"tasks.json": tasks, "displays.json": displays,
             "trial_template.json": make_template(), "scoring_spec.json": SCORING_SPEC}
    sums = {}
    for fn, obj in files.items():
        b = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()
        with open(os.path.join(out, fn), "wb") as fh:
            fh.write(b)
        sums[fn] = hashlib.sha256(b).hexdigest()
    _render(displays[0]["signed"], os.path.join(out, "example_signed.png"))
    _render(displays[0]["decomposed"], os.path.join(out, "example_decomposed.png"))
    return sums


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="build")
    for k, v in build(ap.parse_args().out).items():
        print(v, k)
