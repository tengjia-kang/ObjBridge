#!/usr/bin/env python3
"""Encode Full or Target R3Bridge query views with ULIP2's aligned text tower."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ulip_inference import EMBED_DIM, l2_normalize, load_ulip2_pointbert


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def phrase_for(record: dict, view: str) -> str:
    if view == "full":
        phrase = record.get("description") or record.get("target_phrase")
    else:
        phrase = record.get("target_phrase")
        if not phrase:
            targets = [item for item in record.get("objects", []) if isinstance(item, dict) and item.get("role") == "target"]
            phrase = targets[0].get("phrase") if len(targets) == 1 else ""
    phrase = str(phrase or "").strip()
    if not phrase:
        raise ValueError(f"empty {view} phrase for {record.get('key')}")
    return phrase


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--output-npy", required=True, type=Path)
    parser.add_argument("--metadata-json", required=True, type=Path)
    parser.add_argument("--view", choices=("full", "target"), required=True)
    parser.add_argument("--ulip-root", type=Path, default=Path("third_party/ULIP"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--cache-root", type=Path, default=Path(".cache/ulip"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input_jsonl)
    if not rows:
        raise ValueError("input query JSONL is empty")
    phrases = [phrase_for(row, args.view) for row in rows]
    if len({str(row.get("key")) for row in rows}) != len(rows):
        raise ValueError("query keys must be unique")
    model, device, provenance = load_ulip2_pointbert(
        ulip_root=args.ulip_root, checkpoint=args.checkpoint, cache_root=args.cache_root, device=args.device, precision=args.precision
    )
    import torch

    chunks = []
    for start in range(0, len(phrases), args.batch_size):
        tokens = model.tokenizer(phrases[start:start + args.batch_size]).to(device)
        with torch.inference_mode():
            chunks.append(l2_normalize(model.encode_text(tokens)).float().cpu().numpy())
    embeddings = np.concatenate(chunks).astype(np.float32)
    if embeddings.shape != (len(rows), EMBED_DIM) or not np.isfinite(embeddings).all():
        raise RuntimeError(f"invalid ULIP text embeddings: {embeddings.shape}")
    indexed = []
    for index, (row, phrase) in enumerate(zip(rows, phrases)):
        copy = dict(row)
        copy["target_phrase"] = phrase
        copy["objects"] = [{"id": "qv", "role": "target", "phrase": phrase, "embedding_idx": index}]
        indexed.append(copy)
    for path in (args.output_jsonl, args.output_npy, args.metadata_json):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in indexed), encoding="utf-8")
    np.save(args.output_npy, embeddings)
    metadata = {"input_jsonl": str(args.input_jsonl.resolve()), "view": args.view, "queries": len(rows),
                "embedding_shape": list(embeddings.shape), **provenance}
    args.metadata_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
