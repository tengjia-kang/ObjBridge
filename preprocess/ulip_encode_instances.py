#!/usr/bin/env python3
"""Encode exported OneFormer3D instances with official ULIP2 PointBERT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ulip_inference import EMBED_DIM, l2_normalize, load_ulip2_pointbert, sample_xyzrgb


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    with path.open("r", encoding="utf-8") as handle:
        if handle.readline().strip() != "ply" or "ascii" not in handle.readline():
            raise ValueError(f"only ASCII PLY is supported: {path}")
        count, properties, in_vertex = None, [], False
        for line in handle:
            fields = line.strip().split()
            if not fields:
                continue
            if fields[0] == "end_header":
                break
            if fields[:2] == ["element", "vertex"]:
                count, in_vertex = int(fields[2]), True
            elif fields[0] == "element":
                in_vertex = False
            elif in_vertex and fields[0] == "property":
                properties.append(fields[-1])
        if count is None:
            raise ValueError(f"PLY vertex header missing: {path}")
        values = np.asarray([line.split()[: len(properties)] for _, line in zip(range(count), handle)], dtype=np.float32)
    names = {name: index for index, name in enumerate(properties)}
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError(f"PLY lacks xyz coordinates: {path}")
    xyz = values[:, [names["x"], names["y"], names["z"]]]
    rgb = values[:, [names["red"], names["green"], names["blue"]]].astype(np.uint8) if {"red", "green", "blue"}.issubset(names) else None
    return xyz, rgb


def file_seed(seed: int, path: Path) -> int:
    return (seed + int(hashlib.sha256(str(path).encode()).hexdigest()[:8], 16)) % (2**32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ulip-root", type=Path, default=Path("third_party/ULIP"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--cache-root", type=Path, default=Path(".cache/ulip"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--npoints", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.npoints < 1:
        raise ValueError("batch size and npoints must be positive")
    instance_paths = sorted(path for path in args.instances_dir.rglob("inst_*.ply") if path.name != "instances_merged.ply")
    if not instance_paths:
        raise FileNotFoundError(f"no instance PLY files under {args.instances_dir}")
    model, device, provenance = load_ulip2_pointbert(
        ulip_root=args.ulip_root, checkpoint=args.checkpoint, cache_root=args.cache_root, device=args.device, precision=args.precision
    )
    import torch

    records, batch, batch_paths = [], [], []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def flush() -> None:
        if not batch:
            return
        dtype = torch.float16 if args.precision == "fp16" else torch.float32
        points = torch.from_numpy(np.stack(batch)).to(device=device, dtype=dtype)
        with torch.inference_mode():
            embeddings = l2_normalize(model.encode_pc(points)).float().cpu().numpy()
        if embeddings.shape != (len(batch), EMBED_DIM) or not np.isfinite(embeddings).all():
            raise RuntimeError(f"invalid ULIP embeddings: {embeddings.shape}")
        for embedding, source in zip(embeddings, batch_paths):
            relative = source.relative_to(args.instances_dir).with_suffix(".npy")
            output = args.output_dir / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            np.save(output, embedding.astype(np.float32))
            records.append({"ply_path": str(source.resolve()), "embedding_path": str(output.resolve()),
                            "points": args.npoints, "channels": 6, "embedding_dim": EMBED_DIM,
                            "preprocess": "deterministic_sample+unit_sphere_xyz+rgb_0_1", **provenance})
        batch.clear(); batch_paths.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for source in instance_paths:
        output = args.output_dir / source.relative_to(args.instances_dir).with_suffix(".npy")
        if output.is_file() and not args.overwrite:
            existing = np.load(output, mmap_mode="r").reshape(-1)
            if existing.shape != (EMBED_DIM,) or not np.isfinite(existing).all():
                raise RuntimeError(f"invalid existing ULIP embedding: {output}")
            records.append({"ply_path": str(source.resolve()), "embedding_path": str(output.resolve()),
                            "points": args.npoints, "channels": 6, "embedding_dim": EMBED_DIM,
                            "preprocess": "deterministic_sample+unit_sphere_xyz+rgb_0_1", **provenance})
            continue
        xyz, rgb = read_ply(source)
        batch.append(sample_xyzrgb(xyz, rgb, args.npoints, file_seed(args.seed, source)))
        batch_paths.append(source)
        if len(batch) == args.batch_size:
            flush()
    flush()
    manifest = args.output_dir / "embedding_index.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    print(json.dumps({"encoded": len(records), "manifest": str(manifest), **provenance}, ensure_ascii=False))


if __name__ == "__main__":
    main()
