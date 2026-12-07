#!/usr/bin/env bash
set -euo pipefail
DATASET="${1:?usage: train_roma.sh <scenedepict|scanrefer|nr3d|3dllm> <bigru|bert>}"
TEXT_ENCODER="${2:?usage: train_roma.sh <scenedepict|scanrefer|nr3d|3dllm> <bigru|bert>}"
GPU_ID="${GPU_ID:?Set GPU_ID explicitly}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-/path/to/data}"
VOCAB_PATH="${VOCAB_PATH:-/path/to/vocab}"
BERT_PATH="${BERT_PATH:-/path/to/bert-base-uncased}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/roma}"
ESA_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "${OUTPUT_ROOT}" = /* ]]; then
  RUN_BASE="${OUTPUT_ROOT}"
else
  RUN_BASE="${ESA_ROOT}/${OUTPUT_ROOT}"
fi

read -r PRESET_EPOCHS PRESET_LR PRESET_LR_UPDATE PRESET_BATCH_SIZE < <(
  "${PYTHON_BIN}" - "${ESA_ROOT}" "${DATASET}" "${TEXT_ENCODER}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from roma_runs import RUN_PRESETS
preset = RUN_PRESETS[(sys.argv[2], sys.argv[3])]
print(preset.epochs, preset.learning_rate, preset.lr_update, preset.batch_size)
PY
)
NUM_EPOCHS="${NUM_EPOCHS:-${PRESET_EPOCHS}}"
LEARNING_RATE="${LEARNING_RATE:-${PRESET_LR}}"
LR_UPDATE="${LR_UPDATE:-${PRESET_LR_UPDATE}}"
BATCH_SIZE="${BATCH_SIZE:-${PRESET_BATCH_SIZE}}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-10}"
EXTRA=()

if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  EXTRA+=(--resume "${RESUME_CHECKPOINT}")
elif [[ "${AUTO_RESUME:-0}" == "1" ]]; then
  CHECKPOINT_DIR="${RUN_ROOT:-${RUN_BASE}/${DATASET}/${TEXT_ENCODER}}/checkpoint"
  while IFS= read -r checkpoint; do
    if "${PYTHON_BIN}" - "${checkpoint}" >/dev/null 2>&1 <<'PY'
import sys
import torch
torch.load(sys.argv[1], map_location="cpu", weights_only=False)
PY
    then
      EXTRA+=(--resume "${checkpoint}")
      break
    fi
  done < <(find "${CHECKPOINT_DIR}" -maxdepth 1 -type f -name 'checkpoint_*.pth' -size +0c -printf '%T@ %p\n' 2>/dev/null | sort -nr | cut -d' ' -f2-)
fi

if [[ "${TEXT_ENCODER}" == "bigru" ]]; then
  cd "$(dirname "$0")/../ESA_BIGRU"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" train.py --data_name "${DATASET}" --data_path "${DATA_ROOT}" --data_root "${DATA_ROOT}" --vocab_path "${VOCAB_PATH}" --img_dim 1024 --embed_size 1024 --num_epochs "${NUM_EPOCHS}" --early_stop_patience "${EARLY_STOP_PATIENCE}" --learning_rate "${LEARNING_RATE}" --lr_update "${LR_UPDATE}" --batch_size "${BATCH_SIZE}" --workers "${WORKERS:-4}" --logger_name "${RUN_ROOT:-${RUN_BASE}/${DATASET}/bigru}/log" --model_name "${RUN_ROOT:-${RUN_BASE}/${DATASET}/bigru}/checkpoint" "${EXTRA[@]}"
else
  cd "$(dirname "$0")/../ESA_BERT"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" train.py --data_name "${DATASET}" --data_path "${DATA_ROOT}" --data_root "${DATA_ROOT}" --vocab_path "${VOCAB_PATH}" --bert_path "${BERT_PATH}" --img_dim 1024 --embed_size 1024 --precomp_enc_type basic --num_epochs "${NUM_EPOCHS}" --early_stop_patience "${EARLY_STOP_PATIENCE}" --learning_rate "${LEARNING_RATE}" --lr_update "${LR_UPDATE}" --batch_size "${BATCH_SIZE}" --workers "${WORKERS:-4}" --logger_name "${RUN_ROOT:-${RUN_BASE}/${DATASET}/bert}/log" --model_name "${RUN_ROOT:-${RUN_BASE}/${DATASET}/bert}/checkpoint" "${EXTRA[@]}"
fi
