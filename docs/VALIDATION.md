# Validation evidence / 验证记录

Packaging date: 2026-11-06. All executed checks used `CUDA_VISIBLE_DEVICES=""`.
No training queue, proposal inference, feature encoding, GPU benchmark, device
reset or remote publication was performed.

## Executed checks

- **8 CPU tests passed** in the assembled repository under Python 3.10.21,
  NumPy 2.2.6. The suite checks independent object maxima, raw fusion, validation
  α selection, native-order ties, wrong/missing/duplicate galleries, view
  alignment, non-finite scores, and complete 56-cell output on synthetic data.
- **56-cell training dry run passed** without data, model imports, output creation
  or subprocess training. All cells preserve an explicitly supplied GPU selector.
- **48 native shell training adapters exercised with a mocked interpreter**
  (six non-RoMa methods × four datasets × two encoders). Their shell argument
  construction and recorded batch sizes passed; no native training/model import
  ran. RoMa's direct commands were covered by the whole-matrix dry run.
- **Independent public-file copy passed the same 8-test suite** in a temporary
  directory with parent `PYTHONPATH` removed. The four ignored external baseline
  trees were absent; the mock shell test exercised the three bundled methods.
  Raw receipt: [STANDALONE_TEST.json](STANDALONE_TEST.json).
- **One real historical cache comparison passed**: ScanRefer/RoMa/BERT selected
  α = 0.81, matching the original recorded α. Maximum difference across
  R@1/R@5/R@10/Rsum/MRR was `1.4210854715202004e-14`. Gallery membership came from
  the independent object-bank scene inventory. Raw receipt:
  [CACHE_COMPARISON.json](CACHE_COMPARISON.json).
- **56 checkpoint option records recovered** using CPU deserialization; weights
  were not copied. Some records omit launch/optimizer details, as documented in
  [PROTOCOL.md](PROTOCOL.md).
- Public-file audit checks Python syntax, shell syntax, the 56 unique matrix
  identities, accidental payloads, large files, machine paths, links and common
  credential patterns. Re-run `python -m tools.audit_release` for current counts.

`configs/paper_reference.json` contains the **historical reference**, extracted
from the original frozen report. It is never returned as computed output or used
to tune test-time parameters. The old historical and corrected Nr3D versions
remain separate.

## Not established by these checks

- GPU environment installation/compiled-op compatibility and successful GPU
  inference or training for any baseline.
- Bitwise training replay or equality of all 56 newly generated model results.
- A numerical rerun of all 56 real score-cache cells. Only the cited one-cell
  historical comparison was run; the 56-cell integration test was synthetic.
- Download availability or checksums of future cloud uploads, or live network
  fetching of pinned third-party repositories.
- Blanket redistribution permission for the four external baseline trees.

Run all checks again after changing code, dependencies or the uploaded assets.
Do not promote dry-run success or synthetic metrics into benchmark claims.

## 中文说明

8 项 CPU 测试、56 配置无执行计划、48 组原生 shell 参数构建测试均已通过。公开文件集复制到独立临时目录后也通过同样测试，没有依赖父仓库导入路径。真实历史缓存仅对照了 ScanRefer/RoMa/BERT 一项，α 为 0.81，指标最大误差约 1.4×10⁻¹⁴；没有重跑全部真实主表。

56 个 checkpoint 参数记录通过 CPU 只读恢复，没有复制权重。本次未验证 GPU 训练/推理、编译算子安装、云盘可用性或完整训练逐位回放。四个缺少许可证文件的基线本地副本不进入默认公开包。后续上传资源后，需执行真实完整矩阵复现，并保存新的输入哈希与验证记录。
