> Historical provenance document. Paths below refer to external artifacts, not files distributed here. Numeric results predate the later Nr3D text repair.

# R3Bridge experiment handoff

Last updated: 2026-07-29 (Asia/Shanghai).

## Final protocol

This document is the source of truth for the corrected scene-disjoint-v1
R3Bridge matrix.

- Datasets: ScanRefer, SceneDepict, SR3D, and Nr3D.
- Retrievers: VSE++, VSE-Infinity, CHAN, ESA, RCL-SGRAF, CRCL, and RoMa.
- Text encoders: Bi-GRU and BERT.
- Matrix size: `4 x 7 x 2 = 56` settings.
- Candidate scope: every scene in each validation or test split.
- Fusion: raw coarse and object scores.
- Language views: Full and Target with fixed `beta=0.5`.
- `alpha`: selected by validation Rsum for each setting and frozen for test.
- Proposals: frozen OneFormer3D predictions.
- Object/text foundation model: frozen OpenShape.
- Target construction: fixed Qwen outputs, except SceneDepict uses
  deterministic `focal_object` extraction from the source description.
- The final default remains OneFormer3D + OpenShape. Mask3D, ULIP-2,
  Uni3D, GT instances, and alternative normalization are controlled
  ablations, not values to mix into the main matrix.
- Excluded: K ablation, retention/CAGS selection, reliability gates,
  and per-query fusion.

The final score is:

```text
S_ctx(q, s)  = max_m cos(E_text(q),     E_3D(o_sm))
S_tgt(q, s)  = max_m cos(E_text(q_tgt), E_3D(o_sm))
S_dual(q, s) = 0.5 * (S_ctx + S_tgt)
S_R3B(q, s)  = (1 - alpha) * S_coarse + alpha * S_dual
```

All validation and test scenes are ranked. There is no Top-K truncation.

## Canonical paths

Final predicted-proposal result root:

```text
<EXTERNAL_RESULTS>/outputs/scene_disjoint_v1/
  r3bridge_all_candidates_raw_focal_v1
```

GT-instance upper bound:

```text
<EXTERNAL_RESULTS>/outputs/scene_disjoint_v1/
  r3bridge_proposals/gt_scannet_openshape_raw_all_candidates_focal_v1
```

Mask3D proposal-source ablation:

```text
<EXTERNAL_RESULTS>/outputs/scene_disjoint_v1/
  r3bridge_proposals/
  mask3d_scannet200_openshape_raw_all_candidates_focal_v1
```

3D foundation-model ablation:

```text
<EXTERNAL_RESULTS>/outputs/scene_disjoint_v1/
  r3bridge_backbones/foundation_model_raw_all_candidates_focal_v1
```

Paper export:

```text
R3_brdge/experiments/main_rq1_results.tex
R3_brdge/experiments/generated/focal_v1_experiment_results.json
R3_brdge/experiments/generated/focal_v1_export_manifest.json
R3_brdge/assets/figures/
```

Do not merge values from older `r3bridge_all_candidates_raw`,
Top-50, min-max, or Uni3D artifacts into final tables.

## Completed main result

Equal-setting test macro:

| Method | R@1 | R@5 | R@10 | Rsum | MRR |
|---|---:|---:|---:|---:|---:|
| Coarse | 7.01 | 23.43 | 35.93 | 66.37 | .1643 |
| R3Bridge | 9.83 | 30.20 | 44.53 | 84.56 | .2081 |

- Mean Delta Rsum: `+18.19`.
- Median Delta Rsum: `+18.26`.
- Positive/non-degradation rate: `56/56`.
- Minimum/maximum Delta Rsum: `+1.21/+47.59`.
- Paired-bootstrap Delta Rsum: `+18.19 [16.71, 19.63]`.
- Bootstrap: 10,000 dataset-stratified paired samples, seed 20260729.

Machine-readable source:

```text
.../r3bridge_all_candidates_raw_focal_v1/report/all_candidates_results.json
```

## Completed analyses

### Global/local and language views

| Variant | R@1 | R@5 | R@10 | Rsum | MRR |
|---|---:|---:|---:|---:|---:|
| Coarse | 7.01 | 23.43 | 35.93 | 66.37 | .1643 |
| Object-only Context | 4.26 | 16.21 | 26.54 | 47.02 | .1194 |
| Object-only Target | 3.95 | 15.83 | 25.02 | 44.80 | .1128 |
| Object-only Dual | 5.37 | 18.98 | 28.93 | 53.28 | .1356 |
| Full bridge | 9.13 | 28.89 | 43.12 | 81.13 | .1992 |
| Target bridge | 9.06 | 28.44 | 42.22 | 79.72 | .1964 |
| Dual | 9.83 | 30.20 | 44.53 | 84.56 | .2081 |

Fixed-beta Rsum for `0,.25,.5,.75,1`:

```text
81.13, 83.75, 84.56, 82.42, 79.72
```

Validation-tuned per-setting beta obtains `83.81`, below fixed `.5`.

### Score fusion

| Rule | R@1 | R@5 | R@10 | Rsum | MRR |
|---|---:|---:|---:|---:|---:|
| Raw | 9.83 | 30.20 | 44.53 | 84.56 | .2081 |
| Min-max | 9.74 | 29.92 | 44.00 | 83.67 | .2062 |
| Z-score | 9.59 | 29.69 | 43.80 | 83.09 | .2044 |
| Rank | 8.64 | 27.65 | 41.52 | 77.81 | .1915 |

Raw is the final choice.

### Object-to-scene lifting

| Lifting | R@1 | R@5 | R@10 | Rsum | MRR |
|---|---:|---:|---:|---:|---:|
| Max | 9.83 | 30.20 | 44.53 | 84.56 | .2081 |
| Mean | 8.98 | 28.00 | 41.93 | 78.91 | .1950 |
| Top-3 Mean | 9.37 | 29.00 | 42.67 | 81.04 | .2009 |
| Top-5 Mean | 9.01 | 27.91 | 41.17 | 78.08 | .1941 |
| LogSumExp | 8.63 | 26.80 | 40.28 | 75.72 | .1882 |

The evaluator processed 280 setting/operator records from 16 shared
proposal matrices. Max reconstructs the canonical cache with maximum
absolute error `1.49e-7`.

Artifacts:

```text
.../analysis/lifting/lifting_results.json
.../analysis/lifting/lifting_summary.md
```

### Proposal upper bound

| Proposals | R@1 | R@5 | R@10 | Rsum | MRR |
|---|---:|---:|---:|---:|---:|
| OneFormer3D | 9.83 | 30.20 | 44.53 | 84.56 | .2081 |
| Mask3D | 10.60 | 32.11 | 46.78 | 89.50 | .2206 |
| GT ScanNet instances | 11.03 | 32.83 | 47.57 | 91.43 | .2254 |

Mask3D adds `+4.94` macro Rsum and improves 55/56 settings. Its frozen
ScanNet200 checkpoint retains 11,140 proposals over 352 scenes using a
`.6` score threshold, 200-point minimum, and 200-instance maximum.
GT proposals add `+6.87` Rsum over OneFormer3D, so proposal quality is
a measured bottleneck.

Artifacts:

```text
.../report/proposal_ablation.json
.../report/proposal_ablation.md
```

### 3D foundation model

OneFormer3D proposals and every retrieval component are fixed. These
are corrected all-gallery/focal-v1 results, not the older Top-50
backbone reports.

| Foundation model | R@1 | R@5 | R@10 | Rsum | MRR |
|---|---:|---:|---:|---:|---:|
| ULIP-2 | 7.33 | 24.11 | 36.70 | 68.14 | .1690 |
| OpenShape | 9.83 | 30.20 | 44.53 | 84.56 | .2081 |
| Uni3D | 7.74 | 25.25 | 38.08 | 71.06 | .1756 |

Each model has 56 summaries and the combined report has 168 records.

Artifacts:

```text
.../foundation_model_raw_all_candidates_focal_v1/report/
  foundation_model_ablation.json
  foundation_model_ablation.md
```

### Query granularity and SceneDepict focal extraction

The corrected query analysis covers 8,560 validation/test queries.

| Dataset | Queries | Full len. | Target len. | Retention | Target success |
|---|---:|---:|---:|---:|---:|
| ScanRefer | 2250 | 25.65 | 3.67 | .136 | 97.2% |
| SceneDepict | 2260 | 113.34 | 4.17 | .041 | 98.9% |
| SR3D | 1800 | 9.41 | 1.34 | .143 | 99.4% |
| Nr3D | 2250 | 20.37 | 3.18 | .171 | 97.8% |

SceneDepict focal validation:

- Validation: 841/850 success, 9 fallbacks.
- Test: 1394/1410 success, 16 fallbacks.
- Success rates: 98.94% and 98.87%.
- Exact source span among successful outputs: 100%.
- Validation/test success gap: 0.076 percentage points.
- Mean target length: 4.10/4.21 tokens.

The old structured SceneDepict parse has a validation/test coverage
mismatch. It may be used only for conditional descriptive
anchor/relation statistics, never as the final target source.

### Retention and CAGS negative result

Corrected Q1-Q4 Target-minus-Full Delta Rsum:

```text
-2.50, -2.80, +0.37, -0.69
```

The pattern is not monotonic.

| Strategy | Rsum |
|---|---:|
| Full | 81.13 |
| Target | 79.72 |
| Global CAGS | 81.30 |
| LODO CAGS | 80.99 |
| Dual | 84.56 |

Retention/CAGS is an appendix negative result. Do not claim that
retention is a transferable selector.

### Efficiency

Measured on one RTX 3090, batch size one, 50 warmups, and 1,000
queries equally stratified across the four test datasets:

| Online component | Mean | Median | P95 (ms/query) |
|---|---:|---:|---:|
| Qwen target generation | 1484.48 | 1347.39 | 2632.66 |
| Full+Target text encoding | 34.68 | 33.89 | 43.54 |
| All-scene object scoring and fusion | .368 | .356 | .453 |

Component-sum mean: `1519.53 ms/query`.
Qwen target success: `99.3%`.
OneFormer3D proposal generation and OpenShape 3D encoding are offline.

### Qualitative analysis

The deterministic selector produced seven distinct cases:

- context view helps;
- target view helps;
- dual view helps;
- global/local complementarity;
- global/local conflict;
- persistent failure;
- GT-proposal recovery.

The strongest proposal diagnosis is `nr3d:000488`: predicted-proposal
Dual gives rank 109, while GT-instance Dual gives rank 1.

### ScanRefer target-parser robustness

The controlled parser substitution study is complete for all 14
ScanRefer retriever--encoder settings. It keeps the Qwen-validation
selected alpha frozen and replaces only the test target parser. All
settings use all 141 test scenes, raw fusion, beta 0.5, max lifting, and
the same OneFormer3D--OpenShape object bank.

| Parser | R@1 | R@5 | R@10 | Rsum | MRR | Delta Rsum vs Qwen |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 9.20 | 29.18 | 43.53 | 81.90 | .2015 | +.00 |
| Gemma-2-9B-IT | 8.94 | 28.57 | 42.86 | 80.36 | .1973 | -1.54 |
| Mistral-7B-Instruct-v0.3 | 9.32 | 29.12 | 43.61 | 82.05 | .2024 | +.14 |

The equal-setting coarse macro Rsum is 61.08. Every parser improves
Rsum over coarse in 14/14 settings. Qwen reproduces the canonical
metrics within `1e-6` for all settings.

The legacy Qwen file in `datasets/scanrefer/llm_parsed` is mostly schema
v1, while Gemma and Mistral use the v2 prompt. The controlled table
therefore uses the exact v2 Qwen output from the main experiment and
the v2 Gemma/Mistral files from that directory.

Artifacts:

```text
<EXTERNAL_RESULTS>/outputs/scene_disjoint_v1/
  r3bridge_all_candidates_raw_focal_v1/analysis/parser_ablation_scanrefer/
```

## Implementation map

Main tools:

```text
tools/parse_scanrefer_with_llm.py
tools/validate_focal_object_targets.py
tools/evaluate_r3bridge_all_candidate_analyses.py
tools/evaluate_r3bridge_retention_cags.py
tools/evaluate_r3bridge_all_candidate_lifting.py
tools/select_r3bridge_all_candidate_qualitative.py
tools/benchmark_r3bridge_efficiency.py
tools/build_r3bridge_shared_scene_score_caches.py
tools/aggregate_gt_instance_upper_bound.py
tools/export_r3bridge_focal_v1_paper_assets.py
tools/build_scanrefer_parser_ablation_targets.py
tools/evaluate_scanrefer_parser_ablation.py
tools/export_mask3d_instances.py
tools/aggregate_mask3d_proposal_ablation.py
tools/aggregate_foundation_model_ablation.py
```

Runners:

```text
scripts/run_scenedepict_focal_v1.sh
scripts/run_gt_instance_all_candidates_focal_v1.sh
scripts/run_r3bridge_focal_v1_paper_suite.sh
scripts/run_scanrefer_parser_ablation.sh
scripts/run_mask3d_openshape_proposal_ablation.sh
scripts/run_foundation_model_all_candidates_focal_v1.sh
```

Paper files:

```text
R3_brdge/manuscript/main.tex
R3_brdge/experiments/experiment_sections.tex
R3_brdge/experiments/appendix_sections.tex
R3_brdge/experiments/main_rq1_results.tex
R3_brdge/assets/figure_sources/build_experiment_figures.py
```

## Re-export command

```bash
python tools/export_r3bridge_focal_v1_paper_assets.py \
  --matrix-root <EXTERNAL_RESULTS>/outputs/scene_disjoint_v1/r3bridge_all_candidates_raw_focal_v1 \
  --gt-root <EXTERNAL_RESULTS>/outputs/scene_disjoint_v1/r3bridge_proposals/gt_scannet_openshape_raw_all_candidates_focal_v1 \
  --paper-root R3_brdge
```

The export must report 56 records and the six analysis sections:
`core`, `efficiency`, `lifting`, `qualitative`, `query`, and
`retention_cags`.

## Completion status

The final all-gallery matrix, Mask3D proposal-source ablation, and
ULIP-2/OpenShape/Uni3D foundation-model ablation are complete. There
is no active experiment process.

## Alpha/beta parameter sensitivity

The two-dimensional parameter study is complete for the representative
RoMa+BERT/ScanRefer setting. It reuses the final frozen full-gallery score
caches, so this is CPU score recombination rather than model retraining or
GPU feature extraction.

Protocol:

```text
fusion: raw
lifting: max
gallery: full test gallery
alpha: .05, .10, .20, .50, .80
beta: 0, .25, .50, .75, 1
metric in the paper figure: R@1
```

The canonical operating point remains validation-selected
`alpha=.81, beta=.5`. Its test metrics are R@1 `13.19`, R@5 `40.78`,
R@10 `57.87`, Rsum `111.84`, and MRR `.2724`. The maxima within the
coarser test visualization grid are descriptive only and must not replace
validation selection. In particular, fixed `beta=.5` is supported by the
56-setting macro study, not by claiming it is optimal for every individual
retriever--encoder--dataset cell.

Artifacts:

```text
tools/evaluate_r3bridge_parameter_grid.py
tools/draw/parameter_sensitivity_3d.py
scripts/run_r3bridge_parameter_grid.sh
final/experiments/generated/parameter_sensitivity/alpha_beta_grid.csv
final/experiments/generated/parameter_sensitivity/alpha_beta_grid.json
final/experiments/generated/parameter_sensitivity/alpha_beta_grid.md
final/assets/figures/alpha_beta_parameter_sensitivity_r1.pdf
final/assets/figures/alpha_beta_parameter_sensitivity_r1.png
```

Do not use
`r3bridge_paper_suite/alpha_sensitivity_roma_bert_scanrefer.json`: its
`alpha=.17` result is from a stale pre-focal cache. The parameter-grid
evaluator now verifies both `selected_alpha` and the canonical test metrics
against the final focal-v1 cell summary before writing any output.
