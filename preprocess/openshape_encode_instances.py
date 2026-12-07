#!/usr/bin/env python3
"""Encode exported OneFormer3D instances with official OpenShape PointBERT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from openshape_inference import EMBED_DIM, encode_points, l2_normalize, load_openshape_pointbert, sample_xyzrgb
from ply_io import read_ply


def file_seed(seed: int, path: Path) -> int:
    return (seed + int(hashlib.sha256(str(path).encode()).hexdigest()[:8], 16)) % (2**32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--openshape-root", type=Path, default=Path("OpenShape"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--cache-root", type=Path, default=Path(".cache/openshape"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--npoints", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed-manifest", type=Path, help="Released relative-instance-path to numeric sampling seed mapping")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.npoints < 1:
        raise ValueError("batch size and npoints must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError(
            f"invalid shard {args.shard_index} for {args.num_shards} shards"
        )
    all_sources = sorted(
        path
        for path in args.instances_dir.rglob("inst_*.ply")
        if path.name != "instances_merged.ply"
    )
    sources = [
        path
        for index, path in enumerate(all_sources)
        if index % args.num_shards == args.shard_index
    ]
    if not sources:
        raise FileNotFoundError(
            f"no instance PLY files for shard {args.shard_index}/"
            f"{args.num_shards} under {args.instances_dir}"
        )
    point_model, _text_model, device, provenance = load_openshape_pointbert(
        openshape_root=args.openshape_root, checkpoint=args.checkpoint, cache_root=args.cache_root, device=args.device
    )
    import torch

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, batch, batch_paths = [], [], []
    supplied_seeds = json.loads(args.seed_manifest.read_text()) if args.seed_manifest else None
    used_seeds = {}
    for source in sources:
        key = source.relative_to(args.instances_dir).as_posix()
        used_seeds[key] = int(supplied_seeds[key]) if supplied_seeds is not None else file_seed(args.seed, source)
    (args.output_dir / f"sampling_seeds_shard{args.shard_index}.json").write_text(json.dumps(used_seeds, indent=2)+"\n")

    def append_record(source: Path, output: Path) -> None:
        records.append({"ply_path": str(source.resolve()), "embedding_path": str(output.resolve()), "points": args.npoints,
                        "channels": 6, "embedding_dim": EMBED_DIM,
                        "preprocess": "deterministic_sample+unit_sphere_xyz+rgb_0_1", **provenance})

    def flush() -> None:
        if not batch:
            return
        points = torch.from_numpy(np.stack(batch)).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            embeddings = l2_normalize(encode_points(point_model, points)).float().cpu().numpy()
        if embeddings.shape != (len(batch), EMBED_DIM) or not np.isfinite(embeddings).all():
            raise RuntimeError(f"invalid OpenShape embeddings: {embeddings.shape}")
        for embedding, source in zip(embeddings, batch_paths):
            output = args.output_dir / source.relative_to(args.instances_dir).with_suffix(".npy")
            output.parent.mkdir(parents=True, exist_ok=True)
            np.save(output, embedding.astype(np.float32))
            append_record(source, output)
        batch.clear(); batch_paths.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for source in sources:
        output = args.output_dir / source.relative_to(args.instances_dir).with_suffix(".npy")
        if output.is_file() and not args.overwrite:
            current = np.load(output, mmap_mode="r").reshape(-1)
            if current.shape != (EMBED_DIM,) or not np.isfinite(current).all():
                raise RuntimeError(f"invalid existing OpenShape embedding: {output}")
            append_record(source, output)
            continue
        xyz, rgb = read_ply(source)
        batch.append(sample_xyzrgb(xyz, rgb, args.npoints, used_seeds[source.relative_to(args.instances_dir).as_posix()]))
        batch_paths.append(source)
        if len(batch) == args.batch_size:
            flush()
    flush()
    manifest_name = (
        "embedding_index.jsonl"
        if args.num_shards == 1
        else (
            f"embedding_index.shard_{args.shard_index:02d}_of_"
            f"{args.num_shards:02d}.jsonl"
        )
    )
    manifest = args.output_dir / manifest_name
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    print(
        json.dumps(
            {
                "encoded": len(records),
                "all_sources": len(all_sources),
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "manifest": str(manifest),
                **provenance,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
