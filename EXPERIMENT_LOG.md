# ObjBridge experiment and release log

## 2026-10-12 — Standalone repository migration

- Scope: original frozen object-to-scene bridging with OpenShape, Uni3D and
  ULIP-2 for text-to-3D scene retrieval. OpenShape remains the default; other
  models are controlled substitutions.
- Source: Cross-Modality-Learning; imported source hashes and original commit
  are recorded in docs/MIGRATION_PROVENANCE.json.
- Reused the pre-existing uncommitted cache-reproduction skeleton. Added
  original submission preprocessing, language records and full-gallery scoring,
  portable three-backbone adapters and environment-driven invocation templates.
- Official Uni3D/OpenShape/ULIP/OneFormer3D checkouts are pinned Git submodules.
  Local historical fork commits could not be fetched from official remotes;
  third_party/pins.yaml records the official commits actually used by this release.
- Validation performed: seven fusion/alignment tests, six encoder CLI checks,
  Python compilation. No fresh GPU extraction, retriever training or full
  56-setting evaluation was performed during migration.
- Reference cache-bundle macro Rsum: Global 66.37, ObjBridge 84.56.
  Exact reproduction requires the matching external inputs and manifest.
- Datasets, model weights, global training implementations and external score
  caches are not redistributed. Their required formats and paths are documented.
- Later 2D/Grounding/geometry and IDeal interactive work remain in the parent
  project, outside this repository's scientific scope.

## Future experiment entry

Record date, hypothesis, backbone/proposal model, split and complete gallery,
input/checkpoint hashes, configuration, validation selection, actual commands,
metrics and paired CI, observed failures, exposure statement, and artifact paths.
Do not mark planned or unrun evaluations as completed.

### Release verification follow-up

- Remote main was recursively cloned into an independent directory, including
  OpenShape's nested dependencies; seven fusion/alignment tests passed there.
- Direct PointBERT module loading avoids unrelated MinkowskiEngine factory
  dependencies without editing upstream source. Added a module-isolation test,
  required OpenShape text-checkpoint documentation, and runtime import dependencies.
- These import/CLI checks do not claim checkpoint-level GPU inference validation.

## 2026-10-12 — Path configuration and smoke verification

- Added configs/paths.example.sh and docs/PATHS.md for upstream source roots,
  RoMa/ScanNet inputs, checkpoints, predicted objects, Global rankings and cache bundles.
- Updated release documentation to focus on the matching reference experiment.
- Smoke test passed on synthetic inputs: two gallery scenes, two queries per
  setting, 56 settings, 224 caches, validation selection and LaTeX output.
  Truncated galleries are rejected. Paths containing spaces were exercised.
- Eight unit tests, six encoder CLI checks, Python compilation and Shell syntax
  checks passed. GPU inference and real benchmark evaluation were not run.
- Official OneFormer3D test.py lacks the legacy export flags; documentation
  explicitly requires existing predicted PLY exports or an export-enabled checkout.
- Commands and observed results are recorded in docs/SMOKE_TEST.md.
