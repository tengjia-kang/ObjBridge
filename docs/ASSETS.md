# Resources and upload checklist

`artifacts/resources.json` is the authoritative download inventory. A null URL,
access code or empty `files` list means **pending upload**, not an executable
download location. The 68 resource entries include 56 individual global model
checkpoints. Supply data only through its owner's permitted access process.

## Bundle layout

```text
objbridge-release-assets/
  prepared-data/                 # Fixed scene-disjoint input for global training
    scanrefer_{train,val,test}.jsonl
    nr3d_{train,val,test}.jsonl
    sr3d_{train,val,test}.jsonl
    3D_Text_Retrv_{train,val,test}_final_sorted.json
    pt2vec_200_random_{train,val,test}.npy
    pt2vec_200_random_pos_{train,val,test}.npy
    3D_Text_Retrv_grid_{train,val,test}.npy
    3D_Text_Retrv_pos_{train,val,test}.npy
    sr3d_grid_{train,val,test}.npy
    sr3d_pos_{train,val,test}.npy
    manifests/                  # Explicit scene_id -> npy_row lists
  vocab/{my_data_vocab,nr3d_vocab}.json
  global/{dataset}/{method}/{encoder}/<checkpoint filename>
  canonical/{dataset}/{val,test}/{queries,target}.jsonl
  objects/{dataset}/{val,test}/{scene_objects.jsonl,scene_embeddings.npy}
  main/
    galleries/{dataset}/{val,test}.json
    caches/{dataset}/{method}/{encoder}/
      val_full.jsonl
      val_target.jsonl
      test_full.jsonl
      test_target.jsonl
  weights/{oneformer3d,openshape,openclip,bert,qwen}/...
  sampling_seeds.json
```

Braces above describe multiple files, not literal filenames. `--cache-root`
points to `main/`. If adapting an older portable bundle with `*_context.jsonl`,
copy those files to `*_full.jsonl` in the new bundle; do not alter their records.
Legacy score fields retain their original meaning.

## File contracts

- Gallery JSON: an independent, nonempty list of unique split scene IDs, e.g.
  `["scene0000_00", "scene0001_00"]`. Build it from published split manifests,
  never from a possibly truncated ranking.
- Canonical queries JSONL: `key`, `query_uid`, `scene_id`, `description`. `key`
  must be unique and unchanged across Context, Target and global ranks.
- Target JSONL: the same identity fields plus `target_phrase`; canonical records
  may include `objects` and parser status/provenance. SceneDepict must use the
  released focal-v1 records for exact historical reproduction.
- Object metadata JSONL: one object per row, `scene_id`, `embedding_idx` and
  stable object identity. Object NPY is float32 `(objects, 1280)`. The embedding
  index points to a row, not necessarily the metadata line number.
- Query embeddings NPY: float32 `(queries, 1280)`, in canonical query order.
- Global ranking JSONL: `key`, `scene_id`, `description`, and `candidates` containing
  every gallery scene exactly once with `scene_id` and numeric `score`.
- Fusion cache JSONL: `key`, `gt_scene_id`, `candidates`; each candidate has
  `scene_id`, `coarse_rank` (1-based), `coarse_score`, `target_score`. In a `full`
  file `target_score` stores Context object evidence; in a `target` file it stores
  Target evidence. Both files must agree on global scores and candidate order.
- Global feature grids: `(scenes, 200, 1024)` and positions `(scenes, 200, 3)`;
  scene order follows the matching manifest. These are upstream global scene
  features, not OpenShape object features.

## Upload workflow

1. Choose one named protocol version, keeping historical and corrected Nr3D
   assets separate. Freeze its splits, parses, feature mappings and checkpoints.
2. Package resources using the layout above. Include a version/readme describing
   data permissions and preprocessing; do not include credentials or machine paths.
3. For each resource fill `url`, `access_code`, `status: "available"`, and a `files`
   list of `{ "path": "relative/to/resource-root", "sha256": "64 hex digits" }`.
   SHA values must be computed from the **actual uploaded files**.
4. Validate a downloaded copy:

   ```bash
   python -m tools.check_assets --resource main-caches \
     --root /path/to/downloaded/main
   ```

5. Run CPU main-table reproduction, retain the emitted input hashes and attach
   its output to the resource version. Do not replace missing resources with
   synthetic examples. For large archives also publish size and archive SHA.

Model hashes quoted in the manuscript are historical references; they are not
a substitute for checking the new uploaded bundle. Sampling seeds and canonical
parsed text are first-class resources, not optional details for exact replay.
