# Proxy-label attribution inference: sealed simulation, proof note, and HCC prototype

Reproducibility artifact for an NSF proposal on inference for feature attributions when training labels come from LLMs, labeling functions, or rule-based extractors and a small verified (gold) subset is available. It contains three parts, follow-up analyses added in v1.0.1, a labeling-function check and a second theory note added in v1.0.2, and a published-guideline check added in v1.0.3. Everything runs on a CPU. No new human-participant data were collected; the wiring check uses the pre-existing SST-2 benchmark, the labeling-function check uses pre-existing WRENCH tasks, and the published-guideline check uses two pre-existing hate-speech datasets.

| Directory | Contents |
|---|---|
| `sealed_eval/` | Prespecified simulation (fixed partition, two known-truth families A and B), its preregistration, the disclosed development runs, the seal (manifest, commit–reveal seed), and the single evaluation run. Also a wiring-only SST-2 smoke arm. |
| `external/` | Frozen inputs referenced by the seal: pilot code, frozen LLM labels, and a regression fixture. The two SST-2 text files are fetched by `fetch_sst2.py`. |
| `theory/proof_note.md` | Joint √n limit for (θ_j, ψ_j) on a frozen partition when the pool and gold fits share the gold items, with the explicit overlap covariance. |
| `theory/override_note.md` | Added in v1.0.2: when off-policy least-squares coefficients keep their signs under rules that override labels, with proof and numerical checks. |
| `hcc_prototype/` | Synthetic materials, scoring rules, unit tests, and an enrollment-planning simulation for the planned decomposed-vs-signed display study (Study 1). |
| `followup/` | Added in v1.0.1: pilot results, a prespecified rerun with feature-specific weights (6 of 8 criteria met), policy-layer comparisons, and the gradient-boosted-tree pilot. See `followup/README.md`. From v1.0.2 it also holds `wrench_lf_check/`, a prespecified check of sign reversals under WRENCH labeling functions (criterion not met; 0 reversals). From v1.0.3 it holds `guideline_check/`, a prespecified check with an annotation checklist published by other researchers (criterion met on one of two datasets, by one word; 0 of 4 and 0 of 7 slurs classified in advance reversed under the checklist). From v1.0.4 it holds `magnitude_check/`, an exploratory, post hoc comparison of attribution magnitudes and ranks on the same data. |
| `fetch_sst2.py`, `replay.py` | Fetch the SST-2 inputs and re-run the sealed evaluation and the smoke arm from this repository. |

## Sealed evaluation

### Protocol
1. Development runs used fixed development seeds. The three development snapshots referenced by the seal are included (`sealed_eval/dev_results*.json`); earlier development choices are described in the preregistration.
2. The preregistration (`eval_PREREG.md`), harness, planner lock, and development results were frozen. Their SHA-256 values, together with those of the external inputs, the environment, and the fixed configuration, are in `MANIFEST.json`. The manifest digest is `af42f2afbab107a8b966a1eaaf21b0539e8b6da559838d680e2a50c1438a79b5`.
3. After the digest was posted, two nonces were each committed by posting sha256(nonce) and then revealed. The posted commits are `2cb477e2a083b7b31564b1ce00aaa45147031d371ea9ff807add8b56e467cb6d` and `bf56d86aa8b244dfbc0a1ff0d5668d83fafb840887735f96109c548c06b12754` (`COMMITS.json`). The seed is `int(sha256(digest + nonce_1 + nonce_2)[:8], 16) = 2480328613` (`SEED.json`); the harness recomputes this derivation and checks each nonce against its commit before running.
4. The evaluation ran once. The output is `eval_results.json` (SHA-256 `ee15e73a9a755b7868736a3e4ce126950496084017d1110db61f59f2f8a5c23c`).

### Files are kept as sealed
After `fetch_sst2.py`, every file in `sealed_eval/` and `external/` is byte-identical to the sealed version, so `MANIFEST.json` can be checked directly. As a result, these files keep artifacts of the original working environment:
- absolute paths of the original machine;
- field and argument names (`ext-claude-2`, `ext-codex`) that label the two nonce providers;
- working notes in Korean in `eval_PREREG.md`, including two development-stage amendments (N1: post-stratified variance; N2: 20,000 T4 replicates) made after the development runs and before the seal, recorded in §9.

`replay.py` redirects the paths at run time without changing any sealed file.

### Results (from `eval_results.json`)
- **H2 fixed-partition gate (primary arm, BY-style intervals).** The gate was met in 7 of 8 regimes.
  - Coverage, wrong-sign rate among declared non-null features, and declaration rate met their criteria in all 8 regimes: coverage 0.948–0.971, wrong-sign ≤ 0.0096, declaration rate 0.268–0.821.
  - In Family B, merged partition, n = 400, the exact-null false-declaration rate was 0.080 (40/500) against a cap of 0.0767. This regime did not meet the gate.
  - Coverage is judged with the BY-style selection-adjusted interval as preregistered. The unadjusted intervals are also reported in the file.
- **T4 variance-formula check (fine partition, n = 800 and 1,600).** A 36/36 and B 30/30 checks fall within the 10% marginal-variance and 0.05 standardized cross-covariance limits.
- **H3 gold-budget planner.** The planner, the support-only rule, and the fixed 1,600 rule all recommended n = 1,600 in both families. Resolution was 0.994 for A and 0.986 for B. Over-recommendation was 0.546 for A and 0.335 for B, and under-recommendation was 0. The width factor 1.5 was not exercised.
- **SST-2 smoke arm** (`sst2_smoke_results.json`). This run is a wiring check with no gate, and its numbers are not evidence for any hypothesis.

### Replay
Requirements:
- Python 3.14.9 with NumPy 2.5.4 for the harness.
- `/usr/bin/python3` with Python 3.14.4, NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, and pyarrow 26.0.1. The evaluation replay validates both recorded environments and all sealed inputs against the manifest. The standalone smoke replay was tested with the versions listed above but does not check them itself; run `sha256sum -c SHA256SUMS` first to check its inputs.

```
/usr/bin/python3 -B fetch_sst2.py                  # once; downloads and checks the SST-2 inputs
sha256sum -c SHA256SUMS
python -B replay.py eval --out /tmp/replay.json    # ~5-7 min
cmp /tmp/replay.json sealed_eval/eval_results.json
/usr/bin/python3 -B replay.py smoke --out-dir /tmp/smoke
cmp /tmp/smoke/sst2_smoke_results.json sealed_eval/sst2_smoke_results.json
```

## Theory note
`theory/proof_note.md` states and proves the joint limit with the stated assumptions: simple-random gold, a partition frozen on a proxy split independent of the pool, and a consistent tuning sequence. It also covers the equivalence of the plug-in and post-stratified variance estimators. The note gives a standard delta-method/CLT argument and does not cover adaptive partitions, nonlinear learners, or cross-fitting.

`theory/override_note.md` (v1.0.2) covers labels that are flipped at random and then overridden by a rule on the policy features. It gives an exact decomposition of the off-policy least-squares coefficients, a sign-preservation condition, and the Gaussian index-model case. The formulas in both notes use notation that GitHub renders correctly; the mathematics of `proof_note.md` is unchanged from v1.0.0. `theory/override_check.py` reproduces `theory/override_check_output.txt`:

```
(cd theory && python -B override_check.py ../external/pilot)
```

## HCC prototype
See `hcc_prototype/README.md`. It contains 13 unit tests, and the build is byte-reproducible. Task difficulty is not calibrated, and the power simulation is for enrollment planning only.

## Data
- SST-2 sentences: Socher et al., 2013, *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank*. They are not redistributed here. `fetch_sst2.py` downloads the train split from the Hugging Face dataset `stanfordnlp/sst2` at a pinned revision, rebuilds the 8,000-item sample with the sealed sampling code, and checks both files against the sealed SHA-256 values.
- WRENCH tasks (IMDb, Yelp, YouTube, SMS): Zhang et al., 2021, *WRENCH: A Comprehensive Benchmark for Weak Supervision*. They are not redistributed here. `followup/wrench_lf_check/fetch_wrench.py` downloads them at a pinned revision and checks their SHA-256 values.
- Davidson tweets (Davidson et al., 2017), HateXplain (Mathew et al., 2021), and the HurtLex lexicon (Bassignana et al., 2018): not redistributed here. `followup/guideline_check/fetch_data.py` downloads them at pinned revisions and checks their SHA-256 values. The posts and several files in that directory contain slurs; `followup/README.md` lists them.
- `labels_P*.jsonl`: item indices, parsed labels, raw model responses, and model identifiers (the two SST-2 text input files are obtained separately), produced by a locally served open-weight LLM following three annotation policies (`external/pilot/label_sst2.py`).

## License
MIT (see `LICENSE`), with these exceptions in `followup/guideline_check/`: `plan.json` and `out/summary.json` contain word selections from HurtLex and are provided under CC BY-NC-SA 4.0; the checklist quoted in `g2_guideline.py` comes from an ACL Anthology paper under CC BY 4.0. The files `out/out_davidson.json` and `out/out_hatexplain.json` in `followup/magnitude_check/` also contain HurtLex words and are under CC BY-NC-SA 4.0. Details are in `followup/guideline_check/THIRD_PARTY.md`. Third-party data keep their original terms.
