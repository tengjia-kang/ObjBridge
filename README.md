# ObjBridge

Training-free object evidence bridging for **text-to-3D scene retrieval**.
This repository separates the original ObjBridge work from later 2D visual
branches, visual grounding and geometry-verification experiments.

## Method

For every scene, retain its predicted objects instead of compressing all object
evidence into one scene embedding. A frozen language–3D model scores each object
against Context and Target text, then lifts object evidence to the scene:

\[
S_O(q,s)=\tfrac12\left[\max_i\cos(t_{Context},p_i)+\max_i\cos(t_{Target},p_i)\right],
\qquad S(q,s)=(1-\alpha)S_G(q,s)+\alpha S_O(q,s).
\]

The original default is **OneFormer3D + OpenShape**. **Uni3D** and **ULIP-2**
are alternative paired object/text backbones. Embeddings from different model
spaces must not be compared directly. All gallery scenes are scored; alpha is
chosen on validation Rsum, then MRR, R@1 and smaller alpha, and fixed for test.
Legacy `R3Bridge` filenames and `coarse` fields remain for cache compatibility.

## Clone with pinned upstream submodules

```bash
git clone --recurse-submodules git@github.com:kangtengjia/ObjBridge.git
cd ObjBridge
# If initially cloned without submodules:
git submodule update --init --recursive
```

Upstream Uni3D, OpenShape, ULIP and OneFormer3D are Git submodules under
`third_party/`; adapters belong to ObjBridge. Commits are pinned by Git and
recorded in [third_party/pins.yaml](third_party/pins.yaml). Each upstream retains
its own license. Weights, datasets and large caches are external inputs.

## Layout

```text
objbridge/     Lightweight raw-fusion ranking and validation selection
preprocess/    Scene/proposal export, object banks and three backbone adapters
language/      Frozen-LLM parsing and Target record preparation
retrieval/     Full-gallery object score caches and analysis evaluator
scripts/       Environment-variable-driven reproduction entry points
tools/         Existing cache-bundle verification, reproduction and tables
configs/       Original 56-setting matrix and backbone configuration
docs/          Reproduction, protocol distinctions and migration provenance
tests/         Fusion, alignment and portable-release checks
third_party/   Official repositories as pinned Git submodules
```

## Reproduction

For cached-score evaluation only:

```bash
pip install -r requirements.txt
OBJBRIDGE_ARTIFACTS=/path/to/ObjBridge-artifacts-v1 bash scripts/reproduce_main.sh
```

For feature extraction, use a CUDA/PyTorch environment compatible with the
selected upstream, install `requirements-inference.txt` and PointNet2 CUDA
operations. See [reproduction instructions](docs/REPRODUCTION.md). Proposal
extraction uses OneFormer3D's separate MMDetection3D environment. Global ranking
files are supplied by the chosen frozen retriever; its training is not bundled.

## Results and protocol versions

The existing Level-1 artifact contract reproduces the **historical** paper
matrix, not the later corrected Nr3D matrix:

| Historical 56-setting macro | R@1 | Rsum | MRR |
|---|---:|---:|---:|
| Global | 7.01 | 66.37 | .1643 |
| ObjBridge | 9.83 | 84.56 | .2081 |

A later Nr3D text repair changes the appropriate values to Global Rsum
**66.3327** and ObjBridge **79.9111** in the corrected parent study. These are
different protocols. Do not combine or present the historical table as corrected
results. See [protocol notes](docs/PROTOCOL.md). Neither caches nor checkpoint
weights are uploaded here; exact numeric reproduction requires the matching
external bundle. Current migration checks do not constitute a fresh GPU or
56-setting reproduction run.

## Development

```bash
python -m unittest discover -s tests -v
```

[Migration record](docs/MIGRATION_PROVENANCE.json) identifies the original
project commit and imported source hashes. Model freezing does not eliminate
upstream pretraining or proposal-supervision exposure.
