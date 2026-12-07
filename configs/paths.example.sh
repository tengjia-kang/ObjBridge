# Copy to paths.local.sh, replace placeholders, then source from the repository root.
export DATA_ROOT=/path/to/released-scene-disjoint-data
export SOURCE_ROOT=/path/to/original-roma-formatted-data
export VOCAB_PATH=/path/to/released-vocab
export BERT_PATH=/path/to/bert-base-uncased
export OUTPUT_ROOT="$PWD/outputs/reproduction"
export CACHE_ROOT=/path/to/objbridge-main-caches
export GLOBAL_RANKING_ROOT="$OUTPUT_ROOT/global_rankings"
export QWEN_MODEL=/path/to/Qwen2.5-7B-Instruct
export ONEFORMER3D_ROOT="$PWD/third_party/checkouts/oneformer3d"
export ONEFORMER3D_CONFIG=/path/to/released-oneformer-inference-config.py
export ONEFORMER3D_CHECKPOINT=/path/to/epoch_104.pth
export OPENSHAPE_ROOT="$PWD/third_party/checkouts/OpenShape"
export OPENSHAPE_CHECKPOINT=/path/to/openshape-model.pt
export OPENSHAPE_OPENCLIP_CHECKPOINT=/path/to/open_clip_pytorch_model.bin
export OBJECT_EXPORT_DIR="$OUTPUT_ROOT/instances"
export OBJECT_FEATURE_DIR="$OUTPUT_ROOT/instance_features"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Set GPU_ID explicitly only when you intend to run model inference/training.
# Prefer a verified physical GPU UUID. There is no default assignment.
