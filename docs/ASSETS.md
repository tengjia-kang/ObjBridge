# External resources

`artifacts/resources.json` records the cache archive filename, archive SHA-256
and hosting status. The committed [file manifest](../artifacts/main-caches.manifest.json)
binds the extracted inputs for the corrected protocol.

After obtaining `objbridge-main-corrected-v1.tar.zst` and its `.sha256` file:

```bash
sha256sum -c objbridge-main-corrected-v1.tar.zst.sha256
tar --zstd -xf objbridge-main-corrected-v1.tar.zst
# From the source checkout
python -m tools.check_assets --resource main-caches --root /path/to/extracted/main
```

The archive contains the `main/` subtree and `SHA256SUMS`. The remaining
resources support reconstruction from frozen models and are obtained
separately through their source's permitted channels.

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
    manifest.json
    galleries/{dataset}/{val,test}.json
    queries/{dataset}/{val,test}.jsonl
    caches/{dataset}/{method}/{encoder}/
      val_full.jsonl
      val_target.jsonl
      test_full.jsonl
      test_target.jsonl
  weights/{oneformer3d,openshape,openclip,bert,qwen}/...
  sampling_seeds.json
```

Braces above describe multiple files, not literal filenames. `--cache-root`
points to `main/`.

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
- Fusion cache JSONL: `key`, `gt_scene_id`, original `description`, `candidates`; each candidate has
  `scene_id`, `coarse_rank` (1-based), `coarse_score`, `target_score`. In a `full`
  file `target_score` stores Context object evidence; in a `target` file it stores
  Target evidence. Both files must agree on global scores and candidate order.
- Global feature grids: `(scenes, 200, 1024)` and positions `(scenes, 200, 3)`;
  scene order follows the matching manifest. These are upstream global scene
  features, not OpenShape object features.

## Versioning

`manifest.json` binds the cache bytes to the protocol
`scene_disjoint_v2_nr3d_fixed`. Use a separate cache root and manifest
for rebuilt inputs. Each canonical query identity file is prepared from
independent split annotations and stores `key`, `scene_id` and the SHA-256
of the original UTF-8 description, in split query order.
