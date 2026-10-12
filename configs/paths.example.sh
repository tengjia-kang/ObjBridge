# Copy to configs/paths.local.sh, edit every /path/to entry, then source it.
# Run from the ObjBridge repository root. Local overrides are not tracked.
export UNI3D_ROOT="$PWD/third_party/Uni3D"
export OPENSHAPE_ROOT="$PWD/third_party/OpenShape"
export ULIP_ROOT="$PWD/third_party/ULIP"
export ONEFORMER3D_ROOT="$PWD/third_party/oneformer3d"

export DATA_ROOT="/path/to/datasets"
export SOURCE_ROOT="$DATA_ROOT/roma_source"
export SCANNET_ROOT="$DATA_ROOT/scannet_prepared"
export OUTPUT_ROOT="/path/to/objbridge_outputs"
export INSTANCES="/path/to/predicted_instance_exports"
export GLOBAL_RANKING_ROOT="/path/to/global_rankings"
export OBJBRIDGE_ARTIFACTS="/path/to/ObjBridge-artifacts-v1"

export OPENSHAPE_CHECKPOINT="/path/to/openshape/model.pt"
export ULIP_CHECKPOINT="/path/to/ulip2/model.pt"
export UNI3D_CHECKPOINT="/path/to/uni3d-g/model.pt"
export OPENSHAPE_OPENCLIP_CHECKPOINT="/path/to/openclip/ViT-bigG-14.bin"
export ULIP_OPENCLIP_CHECKPOINT="$OPENSHAPE_OPENCLIP_CHECKPOINT"
export UNI3D_CLIP_CHECKPOINT="/path/to/openclip/EVA02-E-14-plus.bin"
export ONEFORMER_CONFIG="/path/to/oneformer3d_config.py"
export ONEFORMER_CHECKPOINT="/path/to/oneformer3d/model.pth"
export QWEN_MODEL="/path/to/Qwen2.5-7B-Instruct"
