#!/usr/bin/env bash
set -euo pipefail
: "${GPU_ID:?Set physical GPU index or UUID explicitly.}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

: "${QWEN_MODEL:?Set QWEN_MODEL to the local frozen target-parser checkpoint.}"
: "${QUERY_ANNOTATIONS:?Set QUERY_ANNOTATIONS to the input annotation JSON.}"
: "${PARSE_OUTPUT:?Set PARSE_OUTPUT to the output JSONL path.}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python "$ROOT/language/parse_scanrefer_with_llm.py" \
  --input "$QUERY_ANNOTATIONS" \
  --output "$PARSE_OUTPUT" \
  --model-path "$QWEN_MODEL" \
  --device "${LLM_DEVICE:-cuda}" \
  --seed "${PARSER_SEED:-0}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-256}"

echo "Build canonical target query records with language/build_scene_disjoint_target_queries.py."
