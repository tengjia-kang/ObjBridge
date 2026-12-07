# Original ObjBridge protocol / 原始实验协议

| Item | Frozen main-method choice |
|---|---|
| Corpora | ScanRefer, SceneDepict, Sr3D, Nr3D |
| Retrievers | VSE++, VSE-Infinity, CHAN, ESA, RCL-SGRAF, CRCL, RoMa |
| Global text encoder | BiGRU / BERT (not OpenShape's text tower) |
| Proposals | OneFormer3D; score ≥ 0.8, ≥ 200 points, at most 200 instances |
| Object input | 10,000 XYZRGB points; centroid-centered unit sphere; RGB / 255 |
| Object/text space | Paired frozen OpenShape PointBERT / OpenCLIP ViT-bigG-14, dimension 1280 |
| Text views | Original Context; frozen Target, SceneDepict focal-v1 convention |
| Scoring | L2-normalized embeddings, independent max lifting, β = 0.5 |
| Fusion | Raw scores, full gallery, float32 legacy evaluator arithmetic |
| Selection | α grid 0.00:0.01:1.00; val Rsum → MRR → R@1 → smaller α |
| Ties | Preserve native global candidate order |
| Metrics | R@1/5/10 in percent; Rsum is their sum; MRR in [0,1] |
| Macro | Equal weight per setting, not per query |

`full` means Context, `coarse` means the global scene score. These legacy cache
field names do not imply Top-K retrieval. Candidate lists must contain exactly
the gallery, without duplicate scenes, in contiguous `coarse_rank` order.
Empty object scenes fail explicitly; the release does not silently remove them
or invent a neutral object score.

**Scene identity.** Train/val/test scene membership is fixed. Preserve published
query keys, row order, feature mapping, targets and vocabulary. Sr3D uses an
explicit SceneDepict-format compatibility view for legacy baseline loaders;
output identity remains `sr3d`. `3dllm` is a different corpus and is excluded.
The released split JSON/JSONL and scene-to-row manifests take precedence over a
newly sampled split. The split builder uses seed 20260720; its current Nr3D
branch retains Nr3D text rather than ScanRefer text.

**Historical correction.** The workspace contains an invalidated legacy Nr3D
test-text variant and `scene_disjoint_v2_nr3d_fixed`. Do not mix their targets,
embeddings, rankings or aggregated tables. `tools/repair_nr3d_test_protocol.py`
retains the corresponding validation guard. A cache supplied solely to replay
the historical paper is historical evidence, not proof that a later corrected
protocol has the same main-table values. Record the release resource ID and
hashes; never tune on test to force agreement with a reference number.

**Sampling.** Historical object sampling hashes the *path string* plus seed
20260728. Moving the data changes those seeds. To regenerate the same objects
on another machine, supply the released `--seed-manifest`, a JSON mapping from
relative instance PLY paths to the original numeric seeds. The encoder exports
`sampling_seeds_shardN.json`. Without a supplied map, newly encoded features are
a new run and are not promised bitwise equal to the paper. Reusing canonical
object features avoids this source of variability.

**Training.** ObjBridge itself has no learned parameters. Global retriever
training uses the adapted native objectives and model selection of each
baseline, not ObjBridge's α selection. `configs/training_matrix.json` contains
56 checkpoint option records recovered on CPU. Some checkpoints (notably RoMa)
do not store every command-line option or optimizer/RNG history. Defaults for
missing RoMa flags are the preserved runner's 40 epochs, patience 10, BiGRU
batch 32 / BERT batch 8, seed 20260705, LR update 15. These are disclosed
retraining defaults, not reconstructed evidence of every historical launch.
CRCL's historical external early-stop monitor uses validation R@1 and patience
10 unless the recorded recipe overrides it; it is not the later E47 stage-wise
batch32/patience10 amendment.

## 中文要点

完整 gallery、原始 float32 分数、双视图独立最大值、固定 β=0.5 与验证集选 α 是主方法协议。空对象场景直接报错，不能悄悄删掉。Sr3D 仅借用 SceneDepict 加载格式，输出仍叫 Sr3D，不能使用 3D-LLM 数据代替。

历史 Nr3D 错误文本版本、修正版本和论文历史缓存必须分开记录。发布的划分、查询顺序、解析结果和特征行映射是复现依据；不得在 test 上调参去逼近论文数字。

历史采样种子依赖文件路径。换机器后要通过 `--seed-manifest` 提供原始数值种子，或直接使用发布对象特征。没有种子映射时，新特征只是新运行，不能承诺逐位复现。

56 个 checkpoint 的 `opt` 已提取，但部分 checkpoint 没有保存完整启动参数、优化器与随机数状态。RoMa 缺项采用上述明确默认值，并与“历史已验证参数”区分。基线的模型选择与 ObjBridge α 选择不是同一过程；本仓库不采用后续 E47 的协议修订。
