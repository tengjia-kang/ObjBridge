#!/usr/bin/env bash
set -euo pipefail
DATASET="${1:?usage: train_roma.sh <scenedepict|scanrefer|nr3d|3dllm> <bigru|bert>}"
TEXT_ENCODER="${2:?usage: train_roma.sh <dataset> <bigru|bert>}"
GPU_ID="${GPU_ID:?Set GPU_ID explicitly}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-/path/to/data}"
VOCAB_PATH="${VOCAB_PATH:-/path/to/vocab}"
BERT_PATH="${BERT_PATH:-/path/to/bert-base-uncased}"
if [[ -n "${RUN_ROOT:-}" ]]; then
  RUN_ROOT="${RUN_ROOT}"
elif [[ -n "${OUTPUT_ROOT:-}" ]]; then
  RUN_ROOT="${OUTPUT_ROOT}/${DATASET}/${TEXT_ENCODER}"
else
  RUN_ROOT="runs/roma/${DATASET}/${TEXT_ENCODER}"
fi
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-10}"
cd "$(dirname "$0")/.."
read -r EPOCHS LR_UPDATE LR BATCH <<EOF
$(${PYTHON_BIN} - "${DATASET}" "${TEXT_ENCODER}" <<'PY'
import sys
from roma_runs import RUN_PRESETS
p = RUN_PRESETS[(sys.argv[1], sys.argv[2])]
print(p.epochs, p.lr_update, p.learning_rate, p.batch_size)
PY
)
EOF
EXTRA=()
[[ "${TEXT_ENCODER}" == bert ]] && EXTRA+=(--bert_path "${BERT_PATH}" \
  --bert_learning_rate "${BERT_LEARNING_RATE:-3e-5}" \
  --bert_warmup_steps "${BERT_WARMUP_STEPS:-0}")
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  EXTRA+=(--resume "${RESUME_CHECKPOINT}")
elif [[ "${AUTO_RESUME:-0}" == 1 && -s "${RUN_ROOT}/checkpoint.pth" ]]; then
  EXTRA+=(--resume "${RUN_ROOT}/checkpoint.pth")
fi
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" train.py \
  --data_name "${DATASET}" --data_path "${DATA_ROOT}" --data_root "${DATA_ROOT}" --vocab_path "${VOCAB_PATH}" \
  --text_enc_type "${TEXT_ENCODER}" --img_dim 1024 --embed_size 1024 --precomp_enc_type basic \
  --model_name "${RUN_ROOT}" --logger_name "${RUN_ROOT}/log" --num_epochs "${NUM_EPOCHS:-$EPOCHS}" --early_stop_patience "${EARLY_STOP_PATIENCE}" \
  --learning_rate "${LEARNING_RATE:-$LR}" --lr_update "${LR_UPDATE_OVERRIDE:-$LR_UPDATE}" \
  --batch_size "${BATCH_SIZE:-$BATCH}" --workers "${WORKERS:-4}" "${EXTRA[@]}" "${@:3}"
