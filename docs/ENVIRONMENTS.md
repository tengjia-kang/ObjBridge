# Environments / 环境说明

Use Linux and separate environments. Commands are installation instructions;
no CUDA environment was installed or GPU inference executed during packaging.

| Route | Dependencies | GPU |
|---|---|---|
| Cached evaluation/tests | Python 3.10+, `requirements.txt` (NumPy) | None |
| Baseline training/export | PyTorch + torchvision matching your CUDA runtime; `requirements-training.txt` | Required by native baseline implementations |
| OpenShape | PyTorch, `requirements-inference.txt`, OpenShape source, PointNet2 CUDA extension | Required for official PointBERT operators |
| Proposal export | OneFormer3D's pinned MMEngine/MMDetection3D environment, spconv/MinkowskiEngine as configured | Required for production inference |
| Target regeneration | Local Qwen2.5-7B-Instruct, Transformers, PyTorch | Explicit device; frozen released targets preferred |

The dependency ranges are installation constraints, **not a fully GPU-tested
lockfile**. CUDA/PyTorch/compiled-extension compatibility must follow the pinned
upstream source. Do not install every upstream requirements file into the CPU
evaluation environment. Some upstream files retain their original older Python
requirements; use compatible dedicated environments rather than silently
changing models or precision to satisfy them.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional training environment, after installing the appropriate torch/torchvision:
python -m pip install -r requirements-training.txt
# OpenShape environment, after fetching the pinned sources:
python -m pip install -e third_party/checkouts/Uni3D/dependencies/Pointnet2_PyTorch/pointnet2_ops_lib
```

Baselines also require `pycocotools`, Pillow and NLTK tokenizer resources in the
training environment, even when using scene-level cached features. Supply NLTK
resources (`punkt`, and `punkt_tab` on newer NLTK) ahead of offline runs. Model
loading uses external BERT and OpenCLIP checkpoints; keep `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` after preparation. Set `CUDA_HOME` to your own toolkit
when building extensions; the release does not force an author's CUDA path.

Always record `python --version`, `pip freeze`, GPU UUID, CUDA/driver versions,
source revisions, resource hashes, command and random seeds for a production
run. Batch/precision changes define a different experiment; no automatic
memory-based downgrades are implemented.

中文：缓存评测只需 Python/NumPy。基线、OpenShape、OneFormer3D 使用各自兼容环境；依赖范围不是已完成 GPU 验证的锁文件。先准备词表、BERT/OpenCLIP、NLTK 数据，再离线运行。不要为适配显存自动减小批量或改变精度；本次整理没有安装 CUDA 环境或执行模型推理。
