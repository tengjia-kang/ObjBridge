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

## Matching code, data and artifacts

Use the split/query manifests and feature caches associated with the chosen
experiment. The Level-1 artifact contract and EXPECTED_MACRO constants identify
the supplied reference bundle. Keep query identities, gallery order, score
normalization, native tie rules and validation-selected parameters consistent.
For an explicitly different experiment, `tools/reproduce_main.py
--skip-expected-check` disables only reference numeric assertions; it does not
disable query/candidate alignment or validation selection. Record that
experiment's inputs and configuration separately.

## Exposure and exclusions

Historical test results have been observed. Later analyses do not establish fresh
unobserved generalization. Proposal supervision and global retriever training
exposure must be disclosed; frozen components are not proof of strict system-level
zero-shot evaluation. GT proposals are Oracle diagnostics only.

This repository contains no later EVA image branch, Grounding probes, geometry
relation method, interactive IDeal integration or trained residual adapter.
