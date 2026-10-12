#!/usr/bin/env python3
"""Encode target-only HOAR query objects in the Uni3D/CLIP feature space.

The script deliberately receives every model and output path on the command
line.  This keeps the shared scene bank and text embeddings tied to the same
1024-dimensional Uni3D-compatible CLIP space without embedding experiment
paths in source code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True, help="Target-only structured queries")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-npy", required=True)
    parser.add_argument("--metadata-json", required=True)
    parser.add_argument("--uni3d-root", default="third_party/Uni3D",
                        help="recorded for provenance; text uses Uni3D's aligned CLIP tower")
    parser.add_argument("--ckpt-path", required=True, help="recorded for provenance")
    parser.add_argument("--clip-model", default="EVA02-E-14-plus")
    parser.add_argument("--clip-pretrained", required=True)
    parser.add_argument("--embed-dim", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--view", choices=("full", "target"), default="target")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    uni3d_root = Path(args.uni3d_root).resolve()
    if not uni3d_root.is_dir():
        raise FileNotFoundError(uni3d_root)
    import torch
    import torch.nn.functional as F
    import open_clip

    input_path = Path(args.input_jsonl)
    records = read_jsonl(input_path)
    if not records:
        raise ValueError("input query file is empty")
    phrases: list[str] = []
    positions: list[list[int]] = []
    from encode_text_with_ulip import phrase_for
    for record in records:
        positions.append([len(phrases)])
        phrases.append(phrase_for(record, args.view))

    device = torch.device(args.device)
    model, _, _ = open_clip.create_model_and_transforms(
        model_name=args.clip_model, pretrained=args.clip_pretrained,
        device=device, precision=args.precision,
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.clip_model)
    chunks = []
    for start in range(0, len(phrases), args.batch_size):
        tokens = tokenizer(phrases[start:start + args.batch_size]).to(device)
        with torch.no_grad():
            features = F.normalize(model.encode_text(tokens), dim=-1, p=2)
        chunks.append(features.float().cpu().numpy())
    embeddings = np.concatenate(chunks, axis=0).astype(np.float32)
    if embeddings.ndim != 2 or embeddings.shape != (len(phrases), args.embed_dim):
        raise ValueError(f"unexpected text embedding shape: {embeddings.shape}")

    indexed_records = []
    for record, (index,) in zip(records, positions):
        copied = dict(record)
        copied["objects"] = [{**obj, "embedding_idx": index} if isinstance(obj, dict) and obj.get("role") == "target" else obj
                             for obj in record.get("objects", [])]
        indexed_records.append(copied)
    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in indexed_records), encoding="utf-8")
    output_npy = Path(args.output_npy)
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_npy, embeddings)
    metadata = {
        "input_jsonl": str(input_path.resolve()), "input_sha256": sha256(input_path),
        "queries": len(indexed_records), "phrases": len(phrases), "embedding_shape": list(embeddings.shape),
        "clip_model": args.clip_model, "clip_pretrained": str(Path(args.clip_pretrained).resolve()),
        "text_precision": args.precision, "text_device": str(device),
        "uni3d_checkpoint": str(Path(args.ckpt_path).resolve()), "uni3d_root": str(uni3d_root),
    }
    metadata_path = Path(args.metadata_json)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
