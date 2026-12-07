# 资源准备与上传清单

`artifacts/resources.json` 为统一资源清单。URL、提取码为 null 或 `files` 为空表示**尚未上传**，不是可执行下载链接。目前含 68 个资源项，其中 56 项对应单独的全局模型 checkpoint。数据应通过来源方允许的方式获取。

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
    galleries/{dataset}/{val,test}.json
    caches/{dataset}/{method}/{encoder}/
      val_full.jsonl
      val_target.jsonl
      test_full.jsonl
      test_target.jsonl
  weights/{oneformer3d,openshape,openclip,bert,qwen}/...
  sampling_seeds.json
```

花括号代表多个文件，并非文件名的一部分。`--cache-root` 指向 `main/`。旧便携包若采用 `*_context.jsonl`，在新资源包中复制为 `*_full.jsonl` 即可，不能改变记录内容。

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
| 融合缓存 | `key`、`gt_scene_id`、`candidates`；候选含 `scene_id`、从1开始的 `coarse_rank`、`coarse_score`、`target_score` |
| 全局场景特征 | grid `(场景数,200,1024)`、position `(场景数,200,3)`，不是 OpenShape 对象特征 |

`full` 文件中的 `target_score` 实际存储 Context 对象分数；`target` 文件存储 Target 对象分数。这是兼容历史缓存的命名。两者全局分数、候选顺序必须一致。

## 上传流程

1. 确定唯一协议版本，分开整理历史 Nr3D 与修正版，固定划分、解析、特征映射和权重。
2. 按上述结构打包，加入版本、数据来源许可与预处理说明，排除凭据和本机路径。
3. 补充每个资源的 `url`、`access_code`、`status: "available"` 和 `files`。每个文件记录相对路径 `path` 与真实 SHA-256 `sha256`，未知值不能猜测。
4. 下载一份副本，执行：

   ```bash
   python -m tools.check_assets --resource main-caches \
     --root /path/to/downloaded/main
   ```

5. 执行 CPU 主表复现并保存输出与输入哈希，给大压缩包另附文件大小和压缩包 SHA。

论文中的历史模型哈希不能代替上传包核验。采样种子映射、规范解析记录也是精确复现所需资源；缺失文件不得用合成样本冒充。
