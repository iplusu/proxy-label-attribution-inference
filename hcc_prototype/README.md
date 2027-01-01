# HCC prototype for the Study 1 audit task (no human-subject data)

This directory contains synthetic materials for the planned Study 1 (decomposed vs. signed attribution displays). It holds no participant data and makes no claim about display effects.

## Contents
- `hcc_proto.py` builds the following from a fixed seed:
  - 12 known-truth audit tasks, each with 10–15 features. For each feature the task records a world effect θ, an annotator component ψ, intervals, and guideline flags. Features with |ψ| ≥ 0.10 are the ones a participant should flag.
  - Two matched displays per task:
    - `signed`: φ = θ + ψ with an interval.
    - `decomposed`: θ and ψ as adjacent segments with intervals.
    Features, ordering, policy text, and response controls are identical across the two. Only the decomposition differs.
  - A counterbalanced 12-trial template. It has 4 sequences; each participant sees each task once, with 6 trials per display.
  - Scoring rules:
    - Flagging F1, the primary outcome. An empty response scores 0.
    - Relative regret of a 200-label gold allocation under a fixed utility and unit cost.
    - Brier score of stated confidence. Participants answer on a 0–100 slider; scoring divides by 100.
  - Input checks: an allocation must have one non-negative integer per stratum and sum to 200, otherwise it is scored as invalid; a confidence value outside 0–100 is rejected.
- `test_hcc_proto.py` holds the synthetic-oracle unit tests:
  - Positive control: the oracle scores F1 = 1, regret = 0, and Brier = 0.
  - Negative control: the inverted responder scores F1 = 0.
  - Rules for empty responses and invalid allocations.
  - Optimality of the allocation.
  - Display matching and counterbalance.
  - Byte-identical rebuild.
- `power_sim.py` is an enrollment-planning simulation.
  - Trial-level model: participant and task random intercepts, a participant-by-display random slope, effects of 0.2, 0.3, or 0.4 trial SD, and attrition of 0–30%.
  - Analysis: participant-level paired contrast at α = 0.025.
- `power_sim_4displays.py` (added after v1.0.4) repeats the planning calculation for the four-display Study 1 in the proposal: standard SHAP, signed, decomposed, and decomposed with uncertainty, three trials each.
  - Same variance model and scenarios as `power_sim.py`; participant-level paired contrast (decomposed - signed) at α = 0.025.
  - With 50 completed participants, power is 0.66-0.76 at an effect of 0.3 trial SD, 0.80-0.89 at 0.35, and 0.91-0.96 at 0.4 (`build/power_4displays.json`).
  - `power_sim.py` and `build/power.json` describe the earlier two-display design with six trials per display.

## Reproduce
```
/usr/bin/python3 -B -m unittest -v test_hcc_proto
/usr/bin/python3 -B hcc_proto.py --out build
/usr/bin/python3 -B power_sim.py --out build/power.json
/usr/bin/python3 -B power_sim_4displays.py --out build/power_4displays.json
```
Tested with Python 3.14.4, NumPy 2.5.4, SciPy 1.18.1, and Matplotlib 3.10.7.

## Scope
- Task difficulty is not calibrated. In the decomposed display the features to flag (|ψ| ≥ 0.152) and the others (|ψ| ≤ 0.050) are fully separated, so a threshold rule scores F1 = 1 on every task. The materials demonstrate the task, display, and scoring pipeline only and carry no information about display effects. Study 1 preregistration adds features near the |ψ| threshold to calibrate difficulty.
- The power simulation is for planning only. It works on a standardized latent scale for F1. The study's own analysis is the mixed-effects model described in the proposal.
- The 0.4 effect is scaled by the total trial-level SD. This includes participant and task variance. The within-participant contrast removes the participant intercept; its variance depends on whether task effects are treated as fixed or random. On the participant level a 0.4 trial-SD effect corresponds to d_z ≈ 0.71–0.75 when task random effects enter the per-participant contrast, or 0.74–0.88 when task effects are held fixed (denominator √(slope SD² + 1/3)); both are a different unit from the d_z used for Study 2.
- The simulation grid uses a participant-by-display slope SD of at most 0.3; the grid covers 50, 60, 70, and 80 enrolled participants (`build/power.json`). These are planning values; they do not evaluate the study's completion target or its mixed-effects analysis.
- The display materials include neither the standard SHAP comparator nor the uncertainty-encoding contrast.
