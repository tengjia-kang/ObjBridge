#!/usr/bin/env bash
set -euo pipefail

: "${SOURCE_ROOT:?Set SOURCE_ROOT to the RoMa-formatted source data root.}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to an empty output directory.}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python "$ROOT/preprocess/build_scene_disjoint_roma_splits.py" \
  --source-root "$SOURCE_ROOT" \
  --output-root "$OUTPUT_ROOT/splits" \
  --seed "${SPLIT_SEED:-20260720}"

echo "Built deterministic scene-disjoint splits under $OUTPUT_ROOT/splits"
