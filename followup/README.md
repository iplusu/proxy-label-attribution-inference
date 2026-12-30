# Follow-up analyses (added in v1.0.1, v1.0.2, and v1.0.3; section 7 added after v1.0.3)

Sections 1-4 use the pilot code and frozen labels in `external/pilot/`. Section 5 uses public WRENCH tasks, section 6 uses two public hate-speech datasets, and section 7 reuses the data of sections 5 and 6. No sealed file changed.

| Path | Contents |
|---|---|
| `pilot_overlay/` | Pilot results, the gradient-boosted-tree pilot, uniform gold-only baselines, and exploratory diagnostics. The files keep the original pilot directory layout. |
| `g1_rerun/` | Prespecified rerun of the logistic pilot with feature-specific weights: frozen rules, code, raw rows, and summary. |
| `wrench_lf_check/` | Added in v1.0.2. Prespecified check of attribution sign reversals under labeling functions written by others: frozen rules, code, and results. |
| `guideline_check/` | Added in v1.0.3. Prespecified check of attribution sign reversals when an LLM follows a published annotation checklist: frozen rules, code, labels, results, and a post hoc calculation. |
| `magnitude_check/` | Added after v1.0.3. Exploratory, post hoc comparison of attribution magnitudes and ranks on the fits of sections 5 and 6. |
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

- **Notes on the record.** `PREREG.md` is kept byte-identical to the frozen version, in Korean, with paths of the original machine and working labels. The author and the reviewers named in `PREREG.md` and `APPROVED.txt` are AI agents working under the PI's direction; their review files are not included. Three changes to the proposal text came after the results: the reporting sentence names SST-2, a comparison with a policy layer on gold-only was added, and hypothesis H4 now compares the rectifier with gold-only baselines and the layered estimator with gold-only baselines carrying the same policy layer. The policy-layer comparison is unregistered. Reporting change of 2026-12-28: the proposal presents the preregistered result sentence as a table plus a decision sentence; estimates, denominators, criteria, and the 6-of-8 NOT_PASS outcome are unchanged.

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

## 6. An annotation checklist written by others (`guideline_check/`)
**Content note.** `plan.json`, `out/summary.json`, `PREREG.md`, `g2_guideline.py`, and the downloaded data and paper contain slurs. This page gives counts.

- **Question.** Does an annotation guideline published by other researchers reverse the sign of word attributions relative to human labels, and does the guideline itself cause the reversals?
- **Design.** The pilot's annotator LLM labeled 17,340 Davidson tweets and 14,077 HateXplain posts twice: under the 11-item hate-speech checklist of Waseem and Hovy (2016), and under a neutral prompt that omits the checklist. The estimator and reversal rule are those of section 5. Each dataset has 109 words: 9 targets of the slur criterion selected from HurtLex and the 100 most frequent other words.
- **Choice of data.** The author knew the WRENCH result, expected reversals here, and chose this pair because the checklist's slur criterion differs from the datasets' definitions of hate speech. The check shows whether such reversals can occur; it does not estimate how often they occur in practice.
- **Outcome: criterion met on HateXplain only, by one word** (branch `PASS_GUIDELINE`).

| | Davidson | HateXplain |
|---|---|---|
| posts analyzed | 17,213 | 13,354 |
| reversals under the checklist | 0 of 109 | 1 of 109 |
| reversals under the neutral prompt | 0 of 109 | 2 of 109 |
| slurs classified in advance as opposing the checklist | 4 | 7 |
| of these, reversed under the checklist | 0 | 0 |
| of these, reversed under the neutral prompt | 0 | 1 |
| share labeled hate speech, all posts: human / neutral / checklist | 0.057 / 0.136 / 0.161 | 0.312 / 0.495 / 0.525 |
| share labeled hate speech under the checklist, posts with each opposing slur | 0.08-0.18 | 0.16-0.40 |

The word that reversed under the checklist is *ghetto*. It lies outside the slur set classified in advance. It was stable in all bootstrap samples, did not reverse under the neutral prompt, and moved away from its human-label sign in all 400 paired bootstrap comparisons. No slur that the author expected to reverse did so under the checklist, and the neutral prompt produced more reversals than the checklist.

- **Post hoc calculation (`posthoc/`).** After the result, we simulated for each of the 11 slur-dataset pairs (7 distinct words) how far the positive rate must move to reverse its sign, and compared this threshold with the observed change. Measured relative to human labels alone, 3 of the 11 exceed the threshold under the checklist, and none reversed. Net of the change on all other posts, none exceeds it under the checklist; under the neutral prompt one does, and it is the one that reversed. The proposal therefore measures rule adherence net of the change on other items. This calculation uses 60 simulated draws per step and unadjusted 95% intervals, and it was not registered.
- **Notes on the record.** `PREREG.md` is kept byte-identical to the frozen version, in Korean. Its rules were frozen by hash before labeling (`SHA256SUMS`, digest in `APPROVED.txt`); this is an internal record without an external time stamp, and publication came after the result. Before the freeze, one review round changed wording in `PREREG.md`; the code did not change. The author and the reviewers are AI agents working under the PI's direction. `DEVIATIONS.md` lists changes to the reporting text and to hypothesis H1 made after the result.
- **Model.** The label files name the server alias `qwen38-a5000`. The model was Qwen4-35B-A3B-FP8, served by vLLM at temperature 0; its weight hash was not recorded in `PREREG.md`.
- **Identifiers.** Label files hold row numbers (Davidson) and the post identifiers of the original HateXplain release, with the model's replies of at most four tokens. Every released label can be joined to the corresponding post in the source release. The labels are model output, including output from a deliberately selected checklist comparison. Do not use them to identify or judge authors.
- **Terms.** See `guideline_check/THIRD_PARTY.md`.

```
cd guideline_check
python -B fetch_data.py                 # downloads pinned inputs and checks every frozen file
python -B g2_guideline.py --selftest
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python -B replay.py                      # 3-4 min on 8 threads; compares with out/summary.json
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python -B posthoc/threshold_check.py     # about 7 min
```
`fetch_data.py` needs `pdftotext` (Poppler; the frozen text came from version 26.01.0). `replay.py` repeats the analysis from the frozen labels. It reproduced `out/summary.json` byte for byte with 8 threads; with 1 thread it agreed within the tolerance set in the script. Repeating the labeling itself needs a server with the same model at the address in `g2_guideline.py`.

## 7. Magnitudes and ranks (`magnitude_check/`)
**Content note.** `out/out_davidson.json` and `out/out_hatexplain.json` contain slurs.

- **Status: exploratory and post hoc.** This analysis was run on 2026-12-29, after the results of sections 5 and 6 were known. The metrics and an interpretation rule were written in `PLAN.md` (in Korean) before the computation. The author named there is an AI agent working under the PI's direction. This is an internal record without an external time stamp. No new labels were collected.
- **Question.** Where word attributions keep their signs, do their magnitudes and ranks change with the label source?
- **Measures.** The share of total absolute attribution carried by the words named in the labeling functions (or by the slur targets of the checklist), and the overlap of the ten words with the largest absolute attribution. The overlap is compared with gold-against-gold overlap over 200 random half splits.

| dataset | labels | share of named words, gold -> annotator | top-ten overlap on half splits, gold-gold / gold-annotator | difference (2.5-97.5 percentiles) |
|---|---|---|---|---|
| IMDb | labeling functions | 0.423 -> 0.780 | 8.49 / 5.09 | -3.40 (-5.00, -2.00) |
| Yelp | labeling functions | 0.464 -> 0.795 | 8.71 / 5.95 | -2.77 (-4.03, -1.00) |
| Davidson | LLM, checklist | 0.629 -> 0.526 | 8.51 / 7.77 | -0.74 (-2.00, 1.00) |
| Davidson | LLM, neutral prompt | 0.629 -> 0.499 | 8.51 / 7.47 | -1.04 (-2.03, 1.00) |
| HateXplain | LLM, checklist | 0.312 -> 0.259 | 7.74 / 5.87 | -1.88 (-3.00, 0.00) |
| HateXplain | LLM, neutral prompt | 0.312 -> 0.300 | 7.74 / 6.15 | -1.59 (-3.00, 0.03) |
| YouTube (secondary) | labeling functions | 0.537 -> 0.633 | 8.09 / 8.25 | 0.16 (-2.00, 2.00) |
| SMS (secondary) | labeling functions | 0.664 -> 0.691 | 7.00 / 6.75 | -0.26 (-2.00, 2.00) |

- **Interpretation rule in `PLAN.md`: not met.** A general claim that ranks change required a mean loss of at least two top-ten words, with an interval excluding zero, on at least three of four datasets (IMDb, Yelp, and Davidson and HateXplain under the checklist). Two met it: IMDb and Yelp.
- **Reading.** The labeling functions vote on these keywords, so a larger keyword share is expected in direction. The table gives its size on tasks where no sign reversed. The shares depend on the word set of each task. `out/RESULT.txt` lists the remaining planned measures.
- **Terms.** `out/out_davidson.json` and `out/out_hatexplain.json` contain words selected from HurtLex and are provided under CC BY-NC-SA 4.0 (see `guideline_check/THIRD_PARTY.md`).

After running both `fetch_wrench.py` and `fetch_data.py` (from the repository root, about 7 min per run with six tasks in parallel on 32 cores):

```
cd followup/magnitude_check && mkdir -p /tmp/mag
for t in imdb yelp youtube sms davidson hatexplain; do
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -B mag.py ../wrench_lf_check ../guideline_check $t /tmp/mag
done
python -B show.py        # prints the stored results
```
