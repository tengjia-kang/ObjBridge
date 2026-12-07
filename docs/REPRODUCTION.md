# Reproducing original ObjBridge

[中文](REPRODUCTION.zh-CN.md) · [Protocol](PROTOCOL.md) · [Environments](ENVIRONMENTS.md) · [Assets](ASSETS.md)

Run commands from this repository root. They describe future reproduction;
packaging did not run training, proposal inference or GPU feature extraction.
Resources are pending upload. Start with the released cached-score route when
available, then rebuild individual stages only as needed.

## 1. Installation and paths

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp configs/paths.example.sh configs/paths.local.sh
# Replace /path/to values with local assets; leave source files untouched.
source configs/paths.local.sh
python -m unittest discover -s tests -v
```

`paths.local.sh` is ignored. `SOURCE_ROOT` means RoMa-formatted original inputs;
`DATA_ROOT` means the **published fixed scene-disjoint** root, not raw ScanNet.
Use the separate inference/training environments in ENVIRONMENTS.md. Fetch
third-party sources explicitly, never as a side effect of evaluation:

```bash
python -m tools.fetch_baselines       # pinned baseline source plan
python -m tools.fetch_upstreams       # pinned inference source plan
# In a clean clone, add --execute to fetch. Existing local copies are not replaced.
```

Set `GPU_ID` to a physical device UUID you are authorized to use before GPU work.
No default GPU or queue dispatcher is supplied. In this workspace the current
instruction forbids GPU0–3; all packaging checks therefore used CPU only. General
published examples intentionally contain no machine-specific device assignment.

## 2. Route A: cached-score main table (CPU)

Prepare `main/caches/` and independent `main/galleries/` according to ASSETS.md.

```bash
bash scripts/reproduce_main.sh \
  --cache-root "$CACHE_ROOT" --output "$OUTPUT_ROOT/main"
# Optional single cell, clearly marked as an incomplete main matrix:
bash scripts/reproduce_main.sh \
  --cache-root "$CACHE_ROOT" --output "$OUTPUT_ROOT/single" \
  --dataset scanrefer --method roma --encoder bert
```

Success means 56 distinct settings, each with an α selected **only** on validation,
then `main_results.json`, `main_results.csv`, and `table_main.tex`. JSON includes
per-cell metrics, macro means, resource hashes and a completeness flag. A missing
cell, duplicate query, non-finite score or truncated gallery is an error, never a
silently skipped row. The CLI does not force a result to equal a paper number.

## 3. Route B: rebuild from frozen weights

### 3.1 Fixed inputs and query identity

Prefer the released prepared-data bundle, its scene manifests, canonical queries
and canonical Target records. Keep the historical-paper and corrected Nr3D
versions in different directories. Global model checkpoint filenames for all
56 cells are listed in `configs/training_matrix.json`.

For an independently regenerated split from original RoMa inputs:

```bash
bash scripts/preprocess.sh
```

This emits ScanRefer/Nr3D/SceneDepict under `$OUTPUT_ROOT/splits`, with seed
20260720 and the corrected Nr3D text handling. It does **not** fabricate Sr3D
from another corpus: install the released Sr3D splits/features in the same root.
It also does not regenerate global point-grid features from raw ScanNet. Those
upstream features are an explicit resource dependency. Such regenerated splits
must be matched to the selected release before claiming exact paper replay.

Build canonical query files only when the released records are unavailable:

```bash
python preprocess/build_scene_disjoint_query_jsonl.py \
  --data-root "$DATA_ROOT" --dataset scanrefer --split val \
  --output-jsonl "$OUTPUT_ROOT/canonical/scanrefer/val/queries.jsonl"
```

Repeat for each corpus and val/test. Generate gallery lists from the corresponding
scene-to-row manifests, preserving every split scene. Do not infer them from
query-retrieved Top-K candidates.

Sr3D requires a format compatibility view for legacy training loaders:

```bash
python tools/prepare_sr3d_comparison_view.py \
  --source-root "$DATA_ROOT" \
  --view-root "$DATA_ROOT/compat_views/sr3d_as_scenedepict"
```

This writes small converted annotations and links **within the external data
bundle** to its grid/position arrays. These are not code links to the parent
research repository. The compatibility view must move with its data or be
regenerated; output identity remains `sr3d`.

```bash
python -m tools.prepare_gallery \
  --scene-manifest "$DATA_ROOT/manifests/scanrefer_val_scene_to_row.json" \
  --output "$OUTPUT_ROOT/galleries/scanrefer/val.json"
```

### 3.2 OneFormer3D proposals and OpenShape object features

Use the separate OneFormer3D environment. The repository's modified test
entrypoint contains the historical `ExportInstancesHook`; it no longer assumes
an official upstream CLI supports `--export-instances`.
Supply the released inference config with valid MMDetection3D base-config paths,
prepared ScanNet info PKL and matching data root. Do not use a training config's
validation set accidentally in place of the intended export scene list.

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" python preprocess/export_oneformer3d_instances.py \
  --oneformer3d-root "$ONEFORMER3D_ROOT" \
  --config "$ONEFORMER3D_CONFIG" --checkpoint "$ONEFORMER3D_CHECKPOINT" \
  --export-dir "$OBJECT_EXPORT_DIR" \
  --export-inst-score-thr 0.8 --export-min-points 200 --export-max-insts 200
```

Use `--dry-run` to inspect the constructed command; that does not validate actual
model inference. The wrapper does not modify an external checkout's base configs.
Use a config whose data loader is nonshuffled and matches the info PKL used for
object-bank ID reconstruction. The historical hook names directories by dataset
row index, so using a different info PKL corrupts scene identity.

In the OpenShape environment, with paired text weights and PointNet2 installed:

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" python preprocess/openshape_encode_instances.py \
  --instances-dir "$OBJECT_EXPORT_DIR" --output-dir "$OBJECT_FEATURE_DIR" \
  --openshape-root "$OPENSHAPE_ROOT" --checkpoint "$OPENSHAPE_CHECKPOINT" \
  --device cuda:0 --npoints 10000 --seed 20260728 \
  --seed-manifest /path/to/released/sampling_seeds.json

python preprocess/build_scene_disjoint_object_bank.py \
  --export-dir "$OBJECT_EXPORT_DIR" --emb-dir "$OBJECT_FEATURE_DIR" \
  --info-pkl /path/to/matching_scannet_infos.pkl \
  --scene-ids /path/to/gallery_scanrefer_val.json \
  --output-jsonl "$OUTPUT_ROOT/bank/scanrefer/val/scene_objects.jsonl" \
  --output-npy "$OUTPUT_ROOT/bank/scanrefer/val/scene_embeddings.npy"
```

Repeat the split-scoped bank construction for each gallery. The encoder writes
per-instance NPY features and sampling seed records. Missing object features or
scenes with no retained instances fail. Exact portable regeneration needs the
released seed map because historical seeds hashed absolute path strings.

### 3.3 Target parsing and paired text encoding

For exact evaluation, use released target records, including SceneDepict focal-v1.
Re-running a language model may change wording and is a new artifact version.
The generic parser plus first-object target builder is not a substitute for a
missing canonical SceneDepict focal-v1 file.

To regenerate generic parses explicitly, set `QUERY_ANNOTATIONS` to the input
JSON annotation list and `PARSE_OUTPUT` to a new JSONL file; retain each query's
`query_uid` in input records:

```bash
export QUERY_ANNOTATIONS=/path/to/query_annotations.json
export PARSE_OUTPUT="$OUTPUT_ROOT/parses.jsonl"
bash scripts/parse_queries.sh
python language/build_scene_disjoint_target_queries.py \
  --queries-jsonl /path/to/queries.jsonl --parse-jsonl "$PARSE_OUTPUT" \
  --output-jsonl "$OUTPUT_ROOT/target.jsonl" --strict
```

The parser output joins by `meta.query_uid`; missing IDs fail rather than match
by ambiguous description text. Fallback text is recorded explicitly. Encode
both original Context and Target using OpenShape's paired text tower:

```bash
for view in full target; do
  CUDA_VISIBLE_DEVICES="$GPU_ID" python preprocess/encode_text_with_openshape.py \
    --input-jsonl /path/to/canonical/target.jsonl --view "$view" \
    --output-jsonl "$OUTPUT_ROOT/text/${view}_with_emb.jsonl" \
    --output-npy "$OUTPUT_ROOT/text/${view}.npy" \
    --metadata-json "$OUTPUT_ROOT/text/${view}.metadata.json" \
    --openshape-root "$OPENSHAPE_ROOT" --checkpoint "$OPENSHAPE_CHECKPOINT" \
    --cache-root "$OUTPUT_ROOT/model_cache" --device cuda:0
 done
```

`description` remains the original Context even in a Target record. Both towers
must share the same frozen foundation model space.

### 3.4 Frozen global rankings

Each baseline's source must be present; supply its matching trusted local
checkpoint. Start with the printed plan, then add `--execute` to run:

```bash
python -m tools.baseline export \
  --dataset scanrefer --method roma --encoder bert \
  --data-root "$DATA_ROOT" --vocab-root "$VOCAB_PATH" --bert-path "$BERT_PATH" \
  --checkpoint /path/to/global/scanrefer/roma/bert/model_best.pth \
  --queries /path/to/canonical/scanrefer/val/queries.jsonl \
  --split val --ranking-output "$GLOBAL_RANKING_ROOT/scanrefer/roma/bert/val/ranking.jsonl" \
  --output "$OUTPUT_ROOT/global_runs" --gpu "$GPU_ID"
```

Repeat val/test and all 56 configurations. The adapters export the full gallery;
RoMa outputs are explicitly realigned to canonical query keys. `BERT_PATH`
overrides stale paths embedded in checkpoints. The output is a ranked JSONL
compatible with the shared cache builder. Loading historical pickle-based
checkpoints is intended only for the supplied trusted release files.

### 3.5 Shared object scoring and final evaluation

```bash
python retrieval/build_r3bridge_shared_scene_score_caches.py \
  --dataset scanrefer --split val --view full \
  --coarse-root "$GLOBAL_RANKING_ROOT" \
  --gallery-json /path/to/gallery_scanrefer_val.json \
  --scene-jsonl "$OUTPUT_ROOT/bank/scanrefer/val/scene_objects.jsonl" \
  --scene-npy "$OUTPUT_ROOT/bank/scanrefer/val/scene_embeddings.npy" \
  --query-jsonl "$OUTPUT_ROOT/text/full_with_emb.jsonl" \
  --query-npy "$OUTPUT_ROOT/text/full.npy" \
  --output-root "$OUTPUT_ROOT/rebuilt_main"
```

This shares object similarity across 14 global retriever/encoder pairs. For a
single cell add `--method roma --encoder bert`. Repeat with Target, val/test and
all corpora. The builder copies the verified gallery list to `galleries/` and
writes `caches/{dataset}/{method}/{encoder}/{split}_{full,target}.jsonl`.
Then run Route A with `--cache-root "$OUTPUT_ROOT/rebuilt_main"`.

## 4. Route C: retrain global baselines

Prepare fixed training inputs, vocabulary, BERT and sources first. No ObjBridge
module is trained. The launcher reads all 56 recovered checkpoint option records,
overrides native launch defaults for recorded epochs/LR/batch/LR decay/patience,
and records the actual command and environment in `launch.json`.

```bash
python -m tools.baseline train \
  --dataset scanrefer --method vsepp --encoder bigru \
  --data-root "$DATA_ROOT" --vocab-root "$VOCAB_PATH" --bert-path "$BERT_PATH" \
  --output "$OUTPUT_ROOT/training" --gpu "$GPU_ID"
# Add --execute after inspecting the command above.
# Sequential whole-matrix plan (no background supervisor):
python -m tools.baseline train --all \
  --data-root "$DATA_ROOT" --vocab-root "$VOCAB_PATH" --bert-path "$BERT_PATH" \
  --output "$OUTPUT_ROOT/training" --gpu "$GPU_ID"
```

Outputs reside under `{output}/{dataset}/{method}/{encoder}`. CHAN and
VSE-Infinity select `model_best.pth`; VSE++ uses `model_best.pth.tar`; ESA uses
`checkpoint/model_best.pth`; CRCL uses `checkpoint_dir/model_best.pth.tar`;
RCL-SGRAF uses its named `*_model_best_*.pth.tar` under `checkpoint/`; RoMa uses
`model_best.pth`. Use the actual best file for Route B exports.

For a specific restart, add `--checkpoint /path/to/checkpoint`; `--resume`
automatically uses the copied native method's supported checkpoint convention.
Resume semantics are method-dependent. RoMa restores model/epoch/metrics but its
legacy checkpoint does **not** save optimizer/RNG state, so this is a warm
continuation, not bitwise training replay. The 56 extracted records are available
for inspection, including fields missing from historical checkpoints; see PROTOCOL.

After training, run frozen exports on val/test and the bridge evaluation. New
training results need not equal the single published frozen checkpoint. Never
select epochs or α using test. Do not apply later E47 batch/early-stop amendments.

## 5. Troubleshooting and acceptance

| Symptom | Action |
|---|---|
| Missing resource / pending manifest | Upload/install the named bundle; do not use synthetic scores |
| Full/Target alignment failure | Restore matching canonical query order, keys and global rankings |
| Candidate count mismatch | Export all gallery scenes; Top-50 is not sufficient |
| Wrong Sr3D filenames | Build the explicit compatibility view; keep `sr3d` output identity |
| Nr3D identity guard fails | Check protocol version; never mix corrected text with old embeddings |
| Missing PointNet2 / sparse ops | Use the dedicated upstream-compatible CUDA environment |
| Empty object scene | Audit proposal export, confidence filter and scene mapping; do not drop it |
| Different features after relocating files | Use released seed mapping or published features |
| Missing baseline checkout | Run the pinned source fetch in a clean clone; preserve license boundary |
| Resume differs from a previous run | Inspect native checkpoint contents and optimizer/RNG availability |

Code-only acceptance: CPU tests, CLI dry runs, source audit and independent-copy
execution. Numerical benchmark acceptance requires complete real assets and a
recorded run. GPU training/inference was not validated during packaging; consult
VALIDATION.md for the exact evidence, not the presence of a runnable command.
