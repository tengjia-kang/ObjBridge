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
- Historical and corrected Nr3D results are separate in docs/PROTOCOL.md.
  Cached historical macro Rsum: Global 66.37, ObjBridge 84.56. Corrected parent
  matrix: Global 66.3327, ObjBridge 79.9111. Different protocols, not a method delta.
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
