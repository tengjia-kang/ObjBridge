# 配置 third_party、数据集与权重路径

以下命令均从 ObjBridge 根目录执行。把 `/path/to/...` 替换为当前机器的真实路径。
路径只作为 CLI 参数或环境变量传入，不需要修改 Python 源码。

## 1. 创建本机路径配置

```bash
cp configs/paths.example.sh configs/paths.local.sh
# 编辑 configs/paths.local.sh 中的路径
source configs/paths.local.sh
```

本机配置被 Git 忽略。`DATA_ROOT` 是管理路径的便利变量，程序不会自动读取它；
实际入口使用下表所列参数。所有环境变量在同一个 shell 中设置后再运行命令。

| 内容 | 变量或参数 | 输入要求 |
|---|---|---|
| Uni3D 源码 | `UNI3D_ROOT` / `--uni3d-root` | 包含 `models/uni3d.py` |
| OpenShape 源码 | `OPENSHAPE_ROOT` / `--openshape-root` | 包含 `src/models/ppat.py` |
| ULIP 源码 | `ULIP_ROOT` / `--ulip-root` | 包含 `models/ULIP_models.py` |
| OneFormer3D 源码 | `ONEFORMER3D_ROOT` / `--oneformer3d-root` | 包含 `tools/test.py`；导出功能见第 3 节 |
| RoMa 格式数据 | `SOURCE_ROOT` / `--source-root` | 原始 train/val 的描述、grid、pos 文件 |
| 分割模型数据 | OneFormer 配置的 `data_root` / dataset 路径 | 完成上游预处理的 ScanNet 数据，不是原始 scans 目录 |
| 预测实例 | `INSTANCES` / `--instances-dir` | `scene_id/inst_*.ply`，与原实验对象 ID 一致 |
| 模型权重 | `--checkpoint` 或 `--ckpt-path` | 对应模型版本；与源码目录分开 |
| 文本权重 | `OPENSHAPE_OPENCLIP_CHECKPOINT` 等 | 与所选 3D 模型配对，不混合不同空间 |
| 全场景 Global 排名 | `GLOBAL_RANKING_ROOT` / `--coarse-root` | 所有 gallery 场景及其分数 |
| 精确复现缓存包 | `OBJBRIDGE_ARTIFACTS` / `--artifacts` | 含 `manifest.json`、56 设置的 Context/Target 缓存 |

### third_party 默认布局

```bash
git submodule update --init --recursive
```

默认兄弟目录为 `third_party/Uni3D`、`third_party/OpenShape`、`third_party/ULIP`。
OpenShape/ULIP 适配器会在其源码目录的父目录下寻找
`Uni3D/dependencies/Pointnet2_PyTorch/pointnet2_ops_lib`。

如使用已经存在的源码目录，可直接改环境变量，例如：

```bash
export OPENSHAPE_ROOT=/opt/3d_models/OpenShape
export ULIP_ROOT=/opt/3d_models/ULIP
export UNI3D_ROOT=/opt/3d_models/Uni3D
pip install -e "$UNI3D_ROOT/dependencies/Pointnet2_PyTorch/pointnet2_ops_lib"
```

这三个目录应保持上述兄弟布局。不要随意把 OpenShape 或 ULIP 移到没有
Uni3D 依赖的父目录。仅调整本机路径时，无需修改 `.gitmodules`。
如果要换上游 fork URL，则执行 `git submodule set-url third_party/Uni3D <URL>`，
再同步/更新对应子模块，并记录所用提交；更换提交可能影响特征提取结果。

## 2. 原始数据与固定划分

优先复用已有固定 split、canonical query、预测实例与特征。仅从原始 RoMa
数据构建划分时使用：

```bash
SOURCE_ROOT="$SOURCE_ROOT" OUTPUT_ROOT="$OUTPUT_ROOT" bash scripts/preprocess.sh
```

`SOURCE_ROOT` 不是 ScanNet scans 根目录。例如需有
`scanrefer_train.jsonl`、`scanrefer_val.jsonl`、
`pt2vec_200_random_train.npy`、`pt2vec_200_random_pos_train.npy`，以及对应 val 特征。
Nr3D 使用 `nr3d_train.jsonl`/`nr3d_val.jsonl`，SceneDepict 使用
`3D_Text_Retrv_*_final_sorted.json`；精确文件名及其余输入以
`preprocess/build_scene_disjoint_roma_splits.py` 中的 `source_bundle` 为准。
输出目录包含各语料的 `train/val/test` 和划分记录。复用既有协议时，
不要为了路径调整重新抽样或改变场景集合。

## 3. OneFormer3D 数据路径与实例导出

复制实际模型配置到自己的工作目录，再编辑其中的 `data_root`、各 dataset
的 `data_root`、`ann_file` 与 `data_prefix`。也可使用 `--cfg-options`
覆盖配置，例如 `test_dataloader.dataset.data_root="$SCANNET_ROOT"`；
嵌套 dataset 结构不同，应按实际配置确认键名，不要假定一个根变量自动更新所有项。

**当前官方 OneFormer3D 的 `tools/test.py` 不提供本项目旧导出入口需要的
`--export-instances` 参数。** 因此特征复现优先复用已经导出的预测 PLY；
如需重新导出，需提供支持这些参数的 export-enabled checkout，设置
`ONEFORMER3D_ROOT` 指向它。修改数据路径本身不会增加导出能力。

```bash
python preprocess/export_oneformer3d_instances.py \
  --oneformer3d-root "$ONEFORMER3D_ROOT" \
  --config "$ONEFORMER_CONFIG" --checkpoint "$ONEFORMER_CHECKPOINT" \
  --export-dir "$INSTANCES" \
  --cfg-options "test_dataloader.dataset.data_root=$SCANNET_ROOT" \
  --dry-run
```

Dry-run 仅用于检查命令/配置路径，不是分割模型推理成功的证明。

## 4. 编码已有预测实例

选择一个 backbone；不同模型输出各自的目录：

```bash
python preprocess/openshape_encode_instances.py \
  --openshape-root "$OPENSHAPE_ROOT" --checkpoint "$OPENSHAPE_CHECKPOINT" \
  --instances-dir "$INSTANCES" --output-dir "$OUTPUT_ROOT/features/openshape"

python preprocess/ulip_encode_instances.py \
  --ulip-root "$ULIP_ROOT" --checkpoint "$ULIP_CHECKPOINT" \
  --instances-dir "$INSTANCES" --output-dir "$OUTPUT_ROOT/features/ulip2"

python preprocess/uni3d_encode_instances.py \
  --uni3d-root "$UNI3D_ROOT" --checkpoint "$UNI3D_CHECKPOINT" \
  --instances-dir "$INSTANCES" --output-dir "$OUTPUT_ROOT/features/uni3d" --precision fp32
```

分别建立对象 bank 并使用该 backbone 配对的文本 encoder。
OpenShape/ULIP-2 为 1280 维，Uni3D-G 为 1024 维；同一实验不能交叉混用。
Context/Target 文本编码参数见 [复现流程](REPRODUCTION.md)。

## 5. Global 排名及完整 Gallery 缓存

Global 输入布局：

```text
global_rankings/{dataset}/{retriever}/{encoder}/{val|test}/ranking.jsonl
```

每条记录包含 `key`、正场景 `scene_id` 与 `candidates`；每个 candidate
具有 `scene_id`、`score`。列表包含完整 Gallery，按 native rank 排列。
对象 bank JSONL 使用 `scene_id`、`embedding_idx`，与 NPY 的行号对应；
查询 JSONL 的 `key` 与 Global 记录一致，查询向量行序不得改变。

```bash
DATASET=scanrefer SPLIT=val QUERY_VIEW=full \
GLOBAL_RANKING_ROOT="$GLOBAL_RANKING_ROOT" \
SCENE_JSONL="$OUTPUT_ROOT/banks/openshape.jsonl" \
SCENE_NPY="$OUTPUT_ROOT/banks/openshape.npy" \
QUERY_JSONL="$OUTPUT_ROOT/queries/val_context.jsonl" \
QUERY_NPY="$OUTPUT_ROOT/queries/val_context.npy" \
CACHE_ROOT="$OUTPUT_ROOT/score_cache" bash scripts/evaluate.sh
```

对 val/test、Context/Target 分别运行，并覆盖相同 14 个 retriever/encoder
设置。构建器拒绝缺少 gallery 场景的 Global 排名。

## 6. 最快的缓存复现与冒烟测试

已有匹配的 56 设置缓存包时，不需要加载数据集或模型：

```bash
OBJBRIDGE_ARTIFACTS="$OBJBRIDGE_ARTIFACTS" OUT="$OUTPUT_ROOT/main" \
  bash scripts/reproduce_main.sh
```

缓存包结构：`manifest.json` 与
`main/caches/{dataset}/{retriever}/{encoder}/{val|test}_{context|target}.jsonl`。
它与原始 cache builder 的 `caches/.../{split}_{full|target}.jsonl` 不是同一
命名契约；使用 `tools/package_level1_artifacts.py --help` 对已有矩阵打包。

不依赖数据集、权重或 GPU 的冒烟测试：

```bash
python -m unittest discover -s tests -v
python tools/smoke_test.py
```

冒烟测试使用明确标记的合成向量，验证 Max lifting → 完整 Gallery →
56 设置缓存契约 → 验证选参 → 结果及 LaTeX 输出，不代表真实数据集性能。
