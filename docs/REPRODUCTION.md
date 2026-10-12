# Reproduction and external inputs

## 1. Dependencies

Clone recursively as shown in README. For cache-only evaluation, install
`requirements.txt`. For feature extraction use compatible CUDA/PyTorch versions
and install `requirements-inference.txt`, followed by the upstream instructions:

```bash
pip install -e third_party/Uni3D/dependencies/Pointnet2_PyTorch/pointnet2_ops_lib
```

OneFormer3D requires its own MMDetection3D environment, configuration, dataset
preparation and pretrained checkpoint. Do not merge all upstream environment
requirements blindly. Weights and ScanNet-derived data must be obtained separately
under their original terms. Model inference has not been rerun on GPU during
this repository migration.

## 2. Export predicted objects

```bash
python preprocess/export_oneformer3d_instances.py --help
```

Supply the official model config/checkpoint, prepared data and export directory.
The legacy wrapper requires an export-enabled OneFormer3D `tools/test.py`.
The official pinned test entry point does not implement `--export-instances`.
Reuse existing predicted XYZRGB PLY exports, or supply an export-enabled
checkout with `--oneformer3d-root`. See [PATHS.md](PATHS.md) for the limitation.
Existing predicted exports may be reused; do not substitute GT identity or masks.

## 3. Encode the same object proposals

Set `INSTANCES`, `FEATURES`, and `CHECKPOINT` to external paths. Choose **one**
backbone per object bank. These extraction examples use the same object interface.

```bash
python preprocess/openshape_encode_instances.py --instances-dir "$INSTANCES" \
  --output-dir "$FEATURES" --checkpoint "$CHECKPOINT" \
  --openshape-root third_party/OpenShape

python preprocess/ulip_encode_instances.py --instances-dir "$INSTANCES" \
  --output-dir "$FEATURES" --checkpoint "$CHECKPOINT" \
  --ulip-root third_party/ULIP

python preprocess/uni3d_encode_instances.py --instances-dir "$INSTANCES" \
  --output-dir "$FEATURES" --checkpoint "$CHECKPOINT" \
  --uni3d-root third_party/Uni3D --precision fp32
```

Before either OpenShape object or text encoding, set
`OPENSHAPE_OPENCLIP_CHECKPOINT=/path/to/ViT-bigG-14/open_clip_pytorch_model.bin`.
The point checkpoint and paired text checkpoint are separate required inputs.
The adapter imports only upstream PointBERT, bypassing the unrelated
MinkowskiEngine sparse-convolution factory; the submodule is not patched.

Defaults use 10,000 sampled XYZRGB points, deterministic per-object sampling,
centered unit-sphere XYZ, RGB in [0,1], and normalized output embeddings.
PointBERT OpenShape / colored ULIP-2 use 1280 dimensions; Uni3D-G uses 1024.
The Uni3D-G adapter is specific to its documented giant architecture and fails
on mismatched checkpoint keys. Other Uni3D variants require an explicit adapter.
ULIP accepts `ULIP_OPENCLIP_CHECKPOINT` for local pretrained text weights.

Build the gallery bank with `preprocess/build_scene_object_index.py`, supplying
`--export-dir`, `--emb-dir`, `--output-jsonl` and `--output-npy`.

## 4. Context and Target text

Reuse frozen canonical Target parses when available, or use `language/` scripts.
Encode both language views using the matching text tower:

- `preprocess/encode_text_with_openshape.py --view full|target`.
- `preprocess/encode_text_with_ulip.py --view full|target`.
- `preprocess/encode_text_with_uni3d.py --view full|target`.

Run each with `--help` for required input/output/checkpoint arguments. Uni3D text
uses its paired OpenCLIP checkpoint, with `--clip-pretrained` and `--ckpt-path`;
`--ckpt-path` records the paired point checkpoint, not a text-model checkpoint.
The `full` record must include original `description`; never replace Context
with a class label. Do not compare 1024- and 1280-dimensional model spaces.

## 5. Full-gallery scoring and selection

Supply frozen full-gallery global ranking files and the aligned scene/query banks:

```bash
DATASET=scanrefer SPLIT=val QUERY_VIEW=full \
GLOBAL_RANKING_ROOT=/path/to/global/rankings \
SCENE_JSONL=/path/to/bank.jsonl SCENE_NPY=/path/to/bank.npy \
QUERY_JSONL=/path/to/context.jsonl QUERY_NPY=/path/to/context.npy \
CACHE_ROOT=/path/to/cache bash scripts/evaluate.sh
```

Repeat for Target and val/test with unchanged gallery identities. The cache
builder checks complete split galleries. The standalone cache evaluator uses
`main/caches/{dataset}/{retriever}/{encoder}/{val|test}_{context|target}.jsonl`;
see `tools/package_level1_artifacts.py --help` for packaging existing original
caches into this contract. `retrieval/evaluate_r3bridge_all_candidate_analyses.py`
accepts the original matrix layout directly. Formats are not interchangeable
without this packaging step.

Run `scripts/reproduce_main.sh` with the matching external artifact bundle.
Missing data are explicit errors; no hash or random embeddings are substituted.
Use the matching artifact manifest and follow [protocol](PROTOCOL.md).

See [PATHS.md](PATHS.md) for a complete local path setup and input layouts.
