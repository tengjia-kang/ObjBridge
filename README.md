# ObjBridge

**ObjBridge: Bridging Object-Level Language–3D Models to Text-to-Scene Retrieval**

[中文](README.zh-CN.md) · [Reproduction](docs/REPRODUCTION.md) · [Resources](docs/ASSETS.md) · [Validation](docs/VALIDATION.md)

This independent repository packages the original training-free ObjBridge method
and its 56-setting main evaluation pipeline: four corpora × seven global retrievers × two text
encoders. It includes baseline training adapters, full-gallery ranking export,
OneFormer3D instance export, OpenShape features, frozen target parsing, and CPU
fusion evaluation.

The corrected score-cache bundle is an external artifact. Its SHA-256 manifest
is versioned with the source. Model weights, prepared data, vocabulary files
and canonical parses are also external. Upstream retrievers are trained
separately from the training-free ObjBridge plugin.

## Quick start: CPU evaluation

Use Python 3.10+ from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash scripts/reproduce_main.sh \
  --cache-root /path/to/extracted/main \
  --manifest artifacts/main-caches.manifest.json \
  --output /path/to/local/outputs/main
```

The evaluator verifies the file hashes and canonical query and gallery identities
before writing local JSON, CSV and LaTeX outputs. See the [bundle layout](docs/ASSETS.md).

## Method and protocol

For each query and gallery scene, Context and Target independently select their
highest-scoring object. Their averaged similarity is fused with a frozen global
scene score:

`object = 0.5 * max(context @ objects.T) + 0.5 * max(target @ objects.T)`

`final = (1 - alpha) * global + alpha * object`

All gallery scenes participate. Select `alpha` on validation over 0.00–1.00 in
steps of 0.01, prioritizing Rsum, MRR, R@1, then smaller alpha. Freeze alpha for
test; ties retain native global rank. See [protocol](docs/PROTOCOL.md), including
historical Nr3D corrections and sampling-seed portability.

## Contents

| Directory | Purpose |
|---|---|
| `objbridge/`, `retrieval/` | Validated full-gallery score fusion and cache construction |
| `baselines/`, `tools/` | Seven baseline adapters, training and ranking export |
| `preprocess/`, `language/` | Splits, object features and target preparation |
| `configs/` | Paths, 56-cell checkpoint options, pinned dependencies |
| `artifacts/`, `data/`, `weights/` | Resource descriptions; no payload |
| `third_party/` | OneFormer export overlay and separately obtained upstreams |
| `docs/`, `tests/` | English/Chinese reproduction guides and CPU contract tests |

## Baselines and license

Original release tooling uses [Apache-2.0](LICENSE). Vendored ESA, VSE++, and
VSE-Infinity retain their own licenses. CHAN, CRCL, RCL and RoMa had no license
file in the inspected source trees: their local source copies are ignored by Git
and **must not be included in a public archive without resolving upstream terms**.
A clean clone obtains the pinned sources separately:

```bash
python -m tools.fetch_baselines           # inspect exact URLs and revisions
python -m tools.fetch_baselines --execute # explicit network operation
```

If a fork requires access, pass `--source METHOD=GIT_SOURCE` with a permitted
mirror or local Git repository containing the pinned commit. See [third-party sources](docs/THIRD_PARTY.md).

For training, model inference, inputs, environments, resume behavior, error
recovery and all commands, follow [REPRODUCTION](docs/REPRODUCTION.md).
No installation or test command starts a GPU job; training requires an explicit
GPU and `--execute`. This repository is not connected to research services.
