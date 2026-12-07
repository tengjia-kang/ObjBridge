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
preset = RUN_PRESETS[(sys.argv[1], sys.argv[2])]
print(preset.epochs, preset.lr_update, preset.learning_rate, preset.batch_size)
PY
)
EOF

EXTRA=()
if [[ "${TEXT_ENCODER}" == "bert" ]]; then
  EXTRA+=(--bert_path "${BERT_PATH}" --bert_learning_rate "${BERT_LEARNING_RATE:-3e-5}" \
    --bert_warmup_steps "${BERT_WARMUP_STEPS:-0}" --bert_grad_clip "${BERT_GRAD_CLIP:-1.0}")
fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  EXTRA+=(--resume "${RESUME_CHECKPOINT}")
elif [[ "${AUTO_RESUME:-0}" == "1" && -s "${RUN_ROOT}/checkpoint.pth.tar" ]]; then
  EXTRA+=(--resume "${RUN_ROOT}/checkpoint.pth.tar")
  if [[ -n "${RESUME_LR_SCALE:-}" ]]; then
    EXTRA+=(--resume_lr_scale "${RESUME_LR_SCALE}")
  fi
  if [[ "${RESET_BEST_ON_RESUME:-0}" == "1" ]]; then
    EXTRA+=(--reset_best_on_resume)
  fi
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" train_roma.py \
  --data_name "${DATASET}" --data_root "${DATA_ROOT}" --data_path "${DATA_ROOT}" \
  --vocab_path "${VOCAB_PATH}" --text_enc_type "${TEXT_ENCODER}" \
  --img_dim 1024 --embed_size 1024 --num_epochs "${NUM_EPOCHS:-$EPOCHS}" --early_stop_patience "${EARLY_STOP_PATIENCE}" \
  --learning_rate "${LEARNING_RATE:-$LR}" --lr_update "${LR_UPDATE_OVERRIDE:-$LR_UPDATE}" \
  --batch_size "${BATCH_SIZE:-$BATCH}" --workers "${WORKERS:-4}" \
  --logger_name "${RUN_ROOT}" --max_violation "${EXTRA[@]}" "${@:3}"
