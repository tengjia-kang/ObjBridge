# 外部资源

`artifacts/resources.json` 记录分数缓存归档的名称、压缩包 SHA-256 和托管状态。
`artifacts/main-caches.manifest.json` 记录修正协议的解包文件哈希。
其他数据与权重通过来源方允许的方式获取。

取得 `objbridge-main-corrected-v1.tar.zst` 和对应的 `.sha256` 文件后：

```bash
sha256sum -c objbridge-main-corrected-v1.tar.zst.sha256
tar --zstd -xf objbridge-main-corrected-v1.tar.zst
# 从仓库根目录执行
python -m tools.check_assets --resource main-caches --root /path/to/extracted/main
```

归档只包含主流程的 `main/` 目录和 `SHA256SUMS`。
每个 split 的独立规范查询清单使用 `key`、`scene_id` 和 `description_sha256`。

## 目录约定

```text
objbridge-release-assets/
  prepared-data/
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
    manifests/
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

花括号代表多个文件，并非文件名的一部分。`--cache-root` 指向 `main/`。

## 数据格式

| 文件 | 要求 |
|---|---|
| gallery JSON | 非空、无重复的 scene ID 列表，来自独立划分清单，不能从 Top-K 排名反推 |
| queries JSONL | `key`、`query_uid`、`scene_id`、`description`；跨阶段 key 唯一且不变 |
| target JSONL | 同一身份字段加 `target_phrase`，可保留对象结构与解析状态；SceneDepict 使用发布 focal-v1 结果 |
| 对象索引 | 每行一个对象，含 `scene_id`、稳定 object ID、`embedding_idx` |
| 对象特征 | float32 `(对象数,1280)`，索引显式指向 NPY 行 |
| 查询特征 | float32 `(查询数,1280)`，顺序与查询清单完全一致 |
| 全局排名 | `key`、`scene_id`、`description`、`candidates`；候选含 `scene_id`/`score`，覆盖完整 gallery |
| 融合缓存 | `key`、`gt_scene_id`、`candidates`；顶层还有原始 `description`；候选含 `scene_id`、从1开始的 `coarse_rank`、`coarse_score`、`target_score` |
| 全局场景特征 | grid `(场景数,200,1024)`、position `(场景数,200,3)`，不是 OpenShape 对象特征 |

`full` 文件中的 `target_score` 实际存储 Context 对象分数；`target` 文件存储 Target 对象分数。这是兼容历史缓存的命名。两者全局分数、候选顺序必须一致。

## 版本

`manifest.json` 记录协议 `scene_disjoint_v2_nr3d_fixed` 和输入文件哈希。
重建缓存使用独立目录和新的协议清单。
