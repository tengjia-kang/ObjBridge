#!/usr/bin/env bash
set -euo pipefail
: "${GPU_ID:?Set physical GPU index or UUID explicitly.}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

: "${ONEFORMER3D_ROOT:?Set ONEFORMER3D_ROOT to an external OneFormer3D checkout.}"
: "${ONEFORMER3D_CONFIG:?Set ONEFORMER3D_CONFIG to its inference config.}"
: "${ONEFORMER3D_CHECKPOINT:?Set ONEFORMER3D_CHECKPOINT.}"
: "${OPENSHAPE_ROOT:?Set OPENSHAPE_ROOT to an external OpenShape checkout.}"
: "${OPENSHAPE_CHECKPOINT:?Set OPENSHAPE_CHECKPOINT.}"
: "${OBJECT_EXPORT_DIR:?Set OBJECT_EXPORT_DIR for exported instance PLY files.}"
: "${OBJECT_FEATURE_DIR:?Set OBJECT_FEATURE_DIR for OpenShape embeddings.}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python "$ROOT/preprocess/export_oneformer3d_instances.py" \
  --oneformer3d-root "$ONEFORMER3D_ROOT" \
  --config "$ONEFORMER3D_CONFIG" \
  --checkpoint "$ONEFORMER3D_CHECKPOINT" \
  --export-dir "$OBJECT_EXPORT_DIR" \
  --export-inst-score-thr "${PROPOSAL_SCORE_THRESHOLD:-0.8}" \
  --export-min-points "${MIN_PROPOSAL_POINTS:-200}" \
  --export-max-insts "${MAX_PROPOSALS_PER_SCENE:-200}"

seed_args=()
if [[ -n "${OBJECT_SEED_MANIFEST:-}" ]]; then
  seed_args+=(--seed-manifest "$OBJECT_SEED_MANIFEST")
fi

python "$ROOT/preprocess/openshape_encode_instances.py" \
  --instances-dir "$OBJECT_EXPORT_DIR" \
  --output-dir "$OBJECT_FEATURE_DIR" \
  --openshape-root "$OPENSHAPE_ROOT" \
  --checkpoint "$OPENSHAPE_CHECKPOINT" \
  --npoints "${POINTS_PER_OBJECT:-10000}" \
  --seed "${OBJECT_SAMPLE_SEED:-20260728}" "${seed_args[@]}"

echo "Exported proposals and cached object features. Build split-scoped banks with preprocess/build_scene_disjoint_object_bank.py."
