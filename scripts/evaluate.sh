#!/usr/bin/env bash
set -euo pipefail

: "${DATASET:?Set DATASET.}"
: "${SPLIT:?Set SPLIT to val or test.}"
: "${GLOBAL_RANKING_ROOT:?Set GLOBAL_RANKING_ROOT to frozen full-gallery ranking JSONL files.}"
: "${SCENE_JSONL:?Set SCENE_JSONL to the object-bank metadata JSONL.}"
: "${SCENE_NPY:?Set SCENE_NPY to the object-bank embeddings NPY.}"
: "${QUERY_JSONL:?Set QUERY_JSONL to canonical query records.}"
: "${QUERY_NPY:?Set QUERY_NPY to OpenShape text embeddings for one language view.}"
: "${CACHE_ROOT:?Set CACHE_ROOT for generated full-gallery caches.}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python "$ROOT/retrieval/build_r3bridge_shared_scene_score_caches.py" \
  --gallery-json "${GALLERY_JSON:?Set GALLERY_JSON to the full split scene list}" \
  --dataset "$DATASET" \
  --split "$SPLIT" \
  --view "${QUERY_VIEW:-full}" \
  --coarse-root "$GLOBAL_RANKING_ROOT" \
  --scene-jsonl "$SCENE_JSONL" \
  --scene-npy "$SCENE_NPY" \
  --query-jsonl "$QUERY_JSONL" \
  --query-npy "$QUERY_NPY" \
  --output-root "$CACHE_ROOT"

echo "Run both context and target views for val/test, then use retrieval/evaluate_r3bridge_all_candidate_analyses.py on the completed matrix root."
