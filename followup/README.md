# Follow-up analyses (added in v1.0.1 and v1.0.2)

Sections 1-4 use the pilot code and frozen labels in `external/pilot/`. Section 5 uses public WRENCH tasks. No sealed file changed.

| Path | Contents |
|---|---|
| `pilot_overlay/` | Pilot results, the gradient-boosted-tree pilot, uniform gold-only baselines, and exploratory diagnostics. The files keep the original pilot directory layout. |
| `g1_rerun/` | Prespecified rerun of the logistic pilot with feature-specific weights: frozen rules, code, raw rows, and summary. |
| `wrench_lf_check/` | Added in v1.0.2. Prespecified check of attribution sign reversals under labeling functions written by others: frozen rules, code, and results. |
| `make_workdir.py` | Combines `external/pilot/` and `pilot_overlay/` into a runnable pilot directory. |

## 1. Prespecified rerun with feature-specific weights (`g1_rerun/`)
- **Status.** Exploratory runs on the same pool came first and are disclosed in `PREREG.md` section 1. Methods, criteria, and reporting text were then frozen (`SHA256SUMS`, digest in `APPROVED.txt`), and the analysis ran once on 2026-12-26.
- **Scope.** The rerun uses 200 new gold draws per budget. The pool, annotator labels, and reference signs are those of the pilot, so it is a rerun on the same SST-2 pool and carries no independent-data confirmation.
- **Criteria, applied at each budget.** (1) Policy recall, feature-specific minus shared: lower 95% bound above 0. (2) Policy recall, feature-specific minus gold-only: lower bound above -0.05. (3) Policy wrong-sign rate, feature-specific minus gold-only: upper bound below 0.02. (4) Overall wrong-sign rate of the feature-specific version at most 0.02. PASS requires all four at both budgets.
- **Outcome: NOT_PASS, 6 of 8 criteria met.** All four criteria were met at n = 1,600 and two of four at n = 400. The two unmet criteria, both at n = 400:
  - policy-feature recall against gold-only: difference -0.048, 95% interval [-0.075, -0.023], required lower bound above -0.05;
  - overall wrong-sign rate: 0.0216, required at most 0.02.

| n | method | policy recall | policy wrong-sign | recall | wrong-sign | coverage | recall with policy layer | wrong-sign with policy layer |
|---|---|---|---|---|---|---|---|---|
| 400 | gold-only | 0.348 | 0.103 | 0.479 | 0.021 | 0.843 | 0.924 | 0.018 |
| 400 | rectifier, shared weight | 0.072 | 0.077 | 0.648 | 0.016 | 0.875 | 0.903 | 0.014 |
| 400 | rectifier, feature-specific weights | 0.300 | 0.108 | 0.677 | 0.022 | 0.801 | 0.921 | 0.019 |
| 1600 | gold-only | 0.590 | 0.070 | 0.805 | 0.013 | 0.909 | 0.943 | 0.012 |
| 1600 | rectifier, shared weight | 0.473 | 0.060 | 0.859 | 0.011 | 0.902 | 0.934 | 0.011 |
| 1600 | rectifier, feature-specific weights | 0.592 | 0.065 | 0.863 | 0.012 | 0.877 | 0.943 | 0.012 |

Policy recall covers the three policy features with a nonzero reference sign; policy wrong-sign covers all eight. Coverage is measured against held-out reference point estimates.

- **Notes on the record.** `PREREG.md` is kept byte-identical to the frozen version, in Korean, with paths of the original machine and working labels. The author and the reviewers named in `PREREG.md` and `APPROVED.txt` are AI agents working under the PI's direction; their review files are not included. Three changes to the proposal text came after the results: the reporting sentence names SST-2, a comparison with a policy layer on gold-only was added, and hypothesis H4 now compares the rectifier with gold-only baselines and the layered estimator with gold-only baselines carrying the same policy layer. The policy-layer comparison is unregistered.

## 2. Policy layer on both estimators (`pilot_overlay/layered_gold_only.py`)
The pilot's layered estimator reads non-policy features from the proxy model. Giving uniform gold-only the same layer yields the same gold requirement for recall 0.90 at a wrong-sign rate of at most 0.02: 50 labels (synthetic) and 400 labels (SST-2) for both estimators. The label savings of the layered estimator in the pilot come from the policy layer. Without the layer, the rectifier reaches SST-2 recall 0.635 at n = 400 and uniform gold-only reaches it at n = 800. At recall 0.90 without the layer, both need 400 labels on synthetic data and more than 1,600 on SST-2.

## 3. Gradient-boosted-tree pilot (`pilot_overlay/gbt.py`, `optionx/gbt_x.py`)
Exploratory, 20 gold draws per budget. On SST-2 the residual rectifier (`ours_gbt`) raised recall over gold-only trees from 0.07 to 0.75 at n = 100 and from 0.71 to 0.93 at n = 1,600. It also raised wrong-sign rates to 0.08-0.14 overall and 0.14-0.35 on policy features (gold-only 0.01-0.03 and 0.03-0.06), and its intervals covered the reference at 0.56-0.77. `ours_pt` chooses feature-specific weights on the same bootstrap that forms the interval; it is a diagnostic. Full tables: `results/gbt_summary.csv`, `optionx/results/x_summary.csv`.

## 4. Other files
- `optionx/linear_gold.py`: uniform gold-only logistic baseline on the pilot's gold draws.
- `per_feature_lambda.py`: exploratory feature-specific weights that preceded the rerun; output in `results/per_feature_lambda_output.txt`.
- `results/`: raw and summary results of the logistic pilot. `report.py` and `t25_record.py` build its tables and provenance example. `plot_figure2.py` draws Figure 2 of the proposal from `results/raw.csv`; `plot_curve_v3.py` draws an earlier version. The plotting scripts and `report.py` also need Matplotlib, and `report.py` needs tabulate (tested with 3.11.2 and 0.10.0; the proposal figure was drawn with Matplotlib 3.10.7).

## 5. Labeling functions written by others (`wrench_lf_check/`)
- **Question.** The pilot's reversals came from guideline rules written for the pilot. This check asks whether labels from published WRENCH labeling functions reverse the sign of word attributions relative to gold labels on the same items.
- **Design.** Labels are the majority vote of the non-abstaining labeling functions. The gold and labeling-function models are logistic regressions on the same word-occurrence features and items. A reversal requires both Bonferroni-adjusted intervals to exclude zero with opposite signs.
- **Criterion.** At least one of the two primary tasks (IMDb, Yelp) must have more reversals than the 95th percentile of gold-against-gold split halves, and at least one reversal stable in 95% of bootstrap samples.
- **Outcome: NOT_PASS.** No word reversed sign in any task.

| task | role | items | words (keywords of the functions) | reversals, adjusted | reversals, unadjusted 95% | agreement with gold |
|---|---|---|---|---|---|---|
| IMDb | primary | 15,729 | 135 (35) | 0 | 1 | 0.763 |
| Yelp | primary | 22,502 | 155 (55) | 0 | 1 | 0.747 |
| YouTube | secondary | 1,258 | 58 (6) | 0 | 0 | 0.922 |
| SMS | secondary | 1,844 | 129 (47) | 0 | 0 | 0.973 |

A reversal can appear only where both adjusted intervals exclude zero: 28 words in IMDb, 44 in Yelp, 13 in YouTube, and 42 in SMS. The check therefore bounds what these samples can resolve and does not establish that published labeling functions preserve every sign.

The two unadjusted reversals are *attractive* (IMDb) and *cheap* (Yelp). They are secondary results and do not meet the criterion. `out/summary.json` holds the estimates for every word. The intervals refer to ridge-penalized coefficients (see `PREREG.md` section 3).
- **Notes on the record.** `PREREG.md` is kept byte-identical to the frozen version, in Korean, with a path of the original machine. Its author and the reviewers named in `APPROVED.txt` are AI agents working under the PI's direction. `DEVIATIONS.md` describes a restart that took place before any result existed. After the result, three passages of the proposal were revised: one introductory sentence, hypothesis H1 (its reversal claim now covers rules classified in advance as opposing a declared gold sign), and the sentence on how T1 extends the pilot comparison.

## Running
Tested with Python 3.13.16, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, SHAP 0.54.1, and pyarrow 26.0.1. Unset `PYTHONPATH` first. From the repository root:

```
python -B fetch_sst2.py
sha256sum -c SHA256SUMS
(cd followup/g1_rerun && sed 's|PILOT/|../../external/pilot/|' SHA256SUMS | sha256sum -c)
PILOT_DIR=external/pilot python -B followup/g1_rerun/recompute.py     # raw.jsonl -> summary.json
PILOT_DIR=external/pilot python -B followup/g1_rerun/smoke.py         # synthetic only
python -B followup/make_workdir.py /tmp/pilot_work && cd /tmp/pilot_work
python -B layered_gold_only.py
python -B optionx/linear_gold.py
python -B per_feature_lambda.py
python -B plot_figure2.py results/raw.csv figure2.png
python -B gbt.py --selftest                                           # several minutes
python -B optionx/gbt_x.py --smoke                                    # checks stored rows
cd - && cd followup/wrench_lf_check
python -B fetch_wrench.py
python -B w1_wrench.py --selftest
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python -B replay.py          # about 1 min; compares with out/summary.json
```
