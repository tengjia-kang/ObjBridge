# 原始 ObjBridge 完整复现指南

[English](REPRODUCTION.md) · [协议](PROTOCOL.md) · [环境](ENVIRONMENTS.md) · [资源](ASSETS.zh-CN.md)

从仓库根目录执行下列命令。建议先用修正后的冻结缓存校验主流程，再按需重建各阶段。

## 1. 安装与路径配置

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp configs/paths.example.sh configs/paths.local.sh
# 将 /path/to 占位替换为实际位置，不修改源代码。
source configs/paths.local.sh
python -m unittest discover -s tests -v
```

`paths.local.sh` 已被 Git 忽略。`SOURCE_ROOT` 指原始 RoMa 格式输入，`DATA_ROOT` 指发布的固定 scene-disjoint 数据根目录，不是 ScanNet 原始扫描目录。训练、OpenShape、OneFormer3D 使用[环境说明](ENVIRONMENTS.md)中的独立环境。

显式获取第三方源码：

```bash
python -m tools.fetch_baselines
python -m tools.fetch_upstreams
# 干净克隆中加入 --execute 才会执行网络获取；存在的本地副本不会被覆盖。
```

需要 GPU 时先显式设置 `GPU_ID`，优先使用已核实且有权限使用的物理 UUID。没有默认 GPU 或自动调度器。

## 2. 路线 A：从冻结分数缓存复现主表

按[资源说明](ASSETS.zh-CN.md)取得归档并验证 SHA-256。

```bash
bash scripts/reproduce_main.sh \
  --cache-root "$CACHE_ROOT" --manifest artifacts/main-caches.manifest.json \
  --output "$OUTPUT_ROOT/main"

# 可先运行一个配置，结果会标记为非完整主矩阵：
bash scripts/reproduce_main.sh \
  --cache-root "$CACHE_ROOT" --manifest artifacts/main-caches.manifest.json \
  --output "$OUTPUT_ROOT/single" \
  --dataset scanrefer --method roma --encoder bert
```

完整运行应覆盖 56 个不同配置，每个配置只在验证集选择 α，再报告 test。输出：

- `main_results.json`：逐配置 α、验证指标、test 指标、宏平均、输入哈希与完整性标记。
- `main_results.csv`：Global/ObjBridge 对照记录。
- `table_main.tex`：可用于论文排版的表格。

评测会检查清单哈希、规范查询的顺序和文本身份，以及每条查询的完整候选图库。

## 3. 路线 B：使用冻结权重重建流程

### 3.1 固定输入、查询与场景身份

优先使用发布的数据划分、scene-to-row 清单、规范查询和 Target 记录。使用修正的 Nr3D 查询。56 个全局模型文件名见 `configs/training_matrix.json`。

若从原始 RoMa 格式数据重新构建划分：

```bash
bash scripts/preprocess.sh
```

输出位于 `$OUTPUT_ROOT/splits`，处理 ScanRefer/Nr3D/SceneDepict，种子为 20260720，并保留修正后的 Nr3D 自身文本。脚本不将其他语料伪装为 Sr3D：Sr3D 的发布划分及特征需要单独放入同一根目录。脚本也不从 ScanNet 原始点云重新训练或生成上游全局 grid 特征；这些是明确列出的资源依赖。新划分必须与目标发布版本核对后，才能声称精确复现。

没有发布查询文件时可重新构建：

```bash
python preprocess/build_scene_disjoint_query_jsonl.py \
  --data-root "$DATA_ROOT" --dataset scanrefer --split val \
  --output-jsonl "$OUTPUT_ROOT/canonical/scanrefer/val/queries.jsonl"
```

对四个语料及 val/test 分别执行。gallery 应来自完整场景清单，不能从 Top-K 检索候选中反推。各阶段必须保留同一 query key、行顺序与真值场景。

Sr3D 为兼容旧基线加载器，需要创建格式视图：

```bash
python tools/prepare_sr3d_comparison_view.py \
  --source-root "$DATA_ROOT" \
  --view-root "$DATA_ROOT/compat_views/sr3d_as_scenedepict"
```

该操作写出少量转换后的标注，并链接到外部数据包内的 grid/position 文件，不是把代码链接回父仓库。移动数据后需要重新生成视图或保持路径有效；实验输出身份仍为 `sr3d`。

```bash
python -m tools.prepare_gallery \
  --scene-manifest "$DATA_ROOT/manifests/scanrefer_val_scene_to_row.json" \
  --output "$OUTPUT_ROOT/galleries/scanrefer/val.json"
```

### 3.2 OneFormer3D 实例与 OpenShape 对象特征

在独立 OneFormer3D 环境执行。仓库携带的导出入口包含历史 `ExportInstancesHook`，不再假设官方入口原生支持 `--export-instances`。

提供发布的推理配置、正确的 MMDetection3D 基础配置路径、ScanNet info PKL 和对应数据根目录。不要误将训练配置默认的验证集当作实际需要导出的场景列表。

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" python preprocess/export_oneformer3d_instances.py \
  --oneformer3d-root "$ONEFORMER3D_ROOT" \
  --config "$ONEFORMER3D_CONFIG" --checkpoint "$ONEFORMER3D_CHECKPOINT" \
  --export-dir "$OBJECT_EXPORT_DIR" \
  --export-inst-score-thr 0.8 --export-min-points 200 --export-max-insts 200
```

可以加 `--dry-run` 检查命令，但这不代表模型推理已通过。包装器不会修改外部 checkout 的基础配置。导出加载器应不打乱顺序，并与后续 scene ID 还原所使用的 info PKL 匹配。建库入口接受 Scene ID 或历史数字行号文件夹，要求每个场景对应唯一文件夹。

切换到已安装 PointNet2 和匹配 OpenCLIP 权重的 OpenShape 环境：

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

按每个 gallery 分别建库。编码器输出逐对象 NPY 及采样种子记录；缺少特征、场景没有保留对象时直接报错。历史种子依赖路径字符串，换机器精确重建必须提供发布的数值种子映射。

### 3.3 Target 解析及配对文本编码

精确评测使用发布的 Target 记录，SceneDepict 使用 focal-v1 版本。重新运行语言模型可能改变措辞，应形成新资源版本。通用解析器及“首对象”构建器不能冒充缺失的规范 SceneDepict focal-v1 记录。

如果明确需要重新解析，将输入标注整理成 JSON 列表，并保留各查询的 `query_uid`：

```bash
export QUERY_ANNOTATIONS=/path/to/query_annotations.json
export PARSE_OUTPUT="$OUTPUT_ROOT/parses.jsonl"
bash scripts/parse_queries.sh
python language/build_scene_disjoint_target_queries.py \
  --queries-jsonl /path/to/queries.jsonl --parse-jsonl "$PARSE_OUTPUT" \
  --output-jsonl "$OUTPUT_ROOT/target.jsonl" --strict
```

解析结果通过 `meta.query_uid` 连接，缺失 ID 不会靠重复描述模糊匹配；fallback 原文会显式记录。使用 OpenShape 配对文本塔编码两种视图：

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

Target 记录中的 `description` 仍必须是原始 Context。对象与文本不得来自不同模型空间。

### 3.4 全局排名导出

准备对应基线代码及可信的发布 checkpoint。先查看命令计划，再加 `--execute` 执行：

```bash
python -m tools.baseline export \
  --dataset scanrefer --method roma --encoder bert \
  --data-root "$DATA_ROOT" --vocab-root "$VOCAB_PATH" --bert-path "$BERT_PATH" \
  --checkpoint /path/to/global/scanrefer/roma/bert/model_best.pth \
  --queries /path/to/canonical/scanrefer/val/queries.jsonl \
  --split val --ranking-output "$GLOBAL_RANKING_ROOT/scanrefer/roma/bert/val/ranking.jsonl" \
  --output "$OUTPUT_ROOT/global_runs" --gpu "$GPU_ID"
```

对 val/test 与 56 配置逐一执行。导出完整 gallery，RoMa 结果会显式对齐规范查询 key。`BERT_PATH` 覆盖 checkpoint 内的旧机器路径。历史 pickle checkpoint 仅用于可信发布文件，不应加载不明来源文件。

### 3.5 对象分数缓存与最终评测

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

该命令为同一语料的 14 个检索器/编码器组合共享对象相似度计算。只构建单配置时加 `--method roma --encoder bert`。对 Target、val/test 和其他语料重复。工具保存独立 gallery，并写出统一缓存结构。随后生成规范查询清单和重建缓存清单，再进行评测。

为每个语料和划分从规范原文生成查询清单。完整矩阵建好后，从重建的根目录生成自己的清单。

```bash
python -m tools.prepare_queries \
  --canonical-queries /path/to/canonical/scanrefer/val/queries.jsonl \
  --output "$OUTPUT_ROOT/rebuilt_main/queries/scanrefer/val.jsonl"
python -m tools.create_cache_manifest \
  --root "$OUTPUT_ROOT/rebuilt_main" --protocol your-rebuilt-version
bash scripts/reproduce_main.sh \
  --cache-root "$OUTPUT_ROOT/rebuilt_main" --output "$OUTPUT_ROOT/rebuilt_results"
```

## 4. 路线 C：重新训练七种全局基线

先准备固定训练数据、词表、BERT 和代码。ObjBridge 本身不训练。启动器读取 56 个 checkpoint 中恢复的参数，用已记录的 epoch、学习率、batch、衰减与 patience 覆盖当前原生启动默认值，并把实际命令与环境写入 `launch.json`。

```bash
python -m tools.baseline train \
  --dataset scanrefer --method vsepp --encoder bigru \
  --data-root "$DATA_ROOT" --vocab-root "$VOCAB_PATH" --bert-path "$BERT_PATH" \
  --output "$OUTPUT_ROOT/training" --gpu "$GPU_ID"
# 检查后加 --execute。

# 全部 56 配置顺序执行的计划，没有后台服务：
python -m tools.baseline train --all \
  --data-root "$DATA_ROOT" --vocab-root "$VOCAB_PATH" --bert-path "$BERT_PATH" \
  --output "$OUTPUT_ROOT/training" --gpu "$GPU_ID"
```

输出位于 `{output}/{dataset}/{method}/{encoder}`：

| 方法 | 常用最佳模型文件 |
|---|---|
| CHAN / VSE-Infinity | `model_best.pth` |
| VSE++ | `model_best.pth.tar` |
| ESA | `checkpoint/model_best.pth` |
| CRCL | `checkpoint_dir/model_best.pth.tar` |
| RCL-SGRAF | `checkpoint/*_model_best_*.pth.tar` |
| RoMa | `model_best.pth` |

用实际生成的最佳模型执行路线 B。显式恢复时加 `--checkpoint /path/to/checkpoint`；`--resume` 使用复制过来的原生 checkpoint 查找约定。不同方法恢复能力不同：RoMa 只恢复模型、epoch、指标，没有保存优化器与随机数状态，是继续训练而非逐位回放。历史记录缺项及默认值在协议说明中单独列出。

重新训练不保证得到论文单次冻结 checkpoint 的完全相同结果。模型选择与 α 均不能查看 test。

## 5. 故障排查与验收

| 现象 | 检查方法 |
|---|---|
| 资源缺失或 manifest 待补 | 上传或安装指定资源，不使用合成分数代替 |
| Context/Target 错位 | 恢复一致的 query key、顺序、真值场景与全局排名 |
| 候选数量不符 | 重新导出完整 gallery，不能使用 Top-50 截断结果 |
| Sr3D 文件名不符 | 构建兼容视图，保留输出身份 sr3d |
| Nr3D 身份校验失败 | 核对历史/修正协议，不能混用旧嵌入 |
| PointNet2 / 稀疏算子缺失 | 使用匹配上游的独立 CUDA 环境 |
| 场景没有对象 | 检查导出、过滤和行号映射，不能删掉场景 |
| 移动数据后特征改变 | 使用数值种子映射或发布特征 |
| 基线目录缺失 | 干净克隆中显式获取固定版本，保留许可边界 |
| 恢复训练不一致 | 检查原方法是否保存优化器、随机状态与训练阶段 |

见[流程验证](VALIDATION.md)。
