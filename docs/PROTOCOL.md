# Protocol versions and interpretation

## Original ObjBridge

- Four corpora × seven frozen global retrievers × two text encoders = 56 settings.
- OneFormer3D predicted proposals; OpenShape default; Uni3D and ULIP-2 are
  controlled backbone substitutions, not additional embedding branches.
- Context and Target are each encoded by the text tower paired with the selected
  3D model. Normalize embeddings and apply object-wise cosine / scene-wise Max.
- Fixed dual-view beta=0.5, raw global/object fusion, validation-only alpha grid
  0:0.01:1. Tie selection Rsum, MRR, R@1, smaller alpha. Native global rank breaks
  final score ties. Every split gallery scene participates.
- No retriever, proposal model, language model or 3D backbone is trained by the bridge.

## Historical vs corrected Nr3D

The pre-existing artifact packaging tools and `EXPECTED_MACRO` constants preserve
the historical paper record (Global Rsum 66.37, ObjBridge 84.56). They must be used
with the corresponding historical bundle. A later text repair produced a different
frozen matrix (Global 66.3327, ObjBridge 79.9111), with protocol identifier
`cc8083809e1fbd859a520197a43fc92acab1a336b80a0d33195dcd7ecc8742e1`.
The corrected score matrices remain external; the standalone repository does not
bundle them or claim its historical defaults reproduce them. For a different
validated bundle, `tools/reproduce_main.py --skip-expected-check` disables only
historical numeric assertions, not input alignment or validation selection.
Document the bundle manifest and protocol explicitly before interpreting outputs.

## Exposure and exclusions

Historical test results have been observed. Later analyses do not establish fresh
unobserved generalization. Proposal supervision and global retriever training
exposure must be disclosed; frozen components are not proof of strict system-level
zero-shot evaluation. GT proposals are Oracle diagnostics only.

This repository contains no later EVA image branch, Grounding probes, geometry
relation method, interactive IDeal integration or trained residual adapter.
