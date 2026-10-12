from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import re
from typing import Dict, List, Optional, Tuple

import numpy as np


_INST_RE = re.compile(
    r"^(?P<object_id_local>inst_\d+)_label_(?P<label>.+?)_score_(?P<score>[-+]?\d+(?:\.\d+)?)\.ply$"
)


def _read_ply_ascii_xyz(ply_path: str) -> np.ndarray:
    with open(ply_path, "r", encoding="utf-8") as f:
        if f.readline().strip() != "ply":
            raise ValueError(f"not a ply file: {ply_path}")
        fmt = f.readline().strip()
        if "ascii" not in fmt:
            raise ValueError(f"only ascii ply supported: {ply_path}")

        n_vertices = None
        props: List[str] = []
        in_vertex = False
        while True:
            line = f.readline()
            if not line:
                raise ValueError("unexpected eof in header")
            line = line.strip()
            if line == "end_header":
                break
            if line.startswith("comment"):
                continue
            if line.startswith("element "):
                parts = line.split()
                in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                if in_vertex:
                    n_vertices = int(parts[2])
                continue
            if in_vertex and line.startswith("property "):
                parts = line.split()
                if len(parts) == 3:
                    props.append(parts[2])

        if n_vertices is None:
            raise ValueError("vertex element not found")
        ix, iy, iz = props.index("x"), props.index("y"), props.index("z")
        xyz = np.empty((n_vertices, 3), dtype=np.float32)
        for i in range(n_vertices):
            vals = f.readline().strip().split()
            xyz[i, 0] = float(vals[ix])
            xyz[i, 1] = float(vals[iy])
            xyz[i, 2] = float(vals[iz])
    return xyz


def _parse_instance_name(file_name: str) -> Optional[Tuple[str, str, float]]:
    m = _INST_RE.match(file_name)
    if not m:
        return None
    return m.group("object_id_local"), m.group("label"), float(m.group("score"))


def _iter_scenes(export_dir: str) -> List[str]:
    if not osp.isdir(export_dir):
        raise FileNotFoundError(export_dir)
    out = []
    for name in os.listdir(export_dir):
        path = osp.join(export_dir, name)
        if osp.isdir(path):
            out.append(name)
    out.sort()
    return out


def _iter_instances(scene_dir: str) -> List[str]:
    fns = []
    for name in os.listdir(scene_dir):
        if name.endswith(".ply") and name.startswith("inst_"):
            fns.append(name)
    fns.sort()
    return fns


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--export-dir", required=True)
    p.add_argument("--emb-dir", required=True)
    p.add_argument("--output-jsonl", required=True)
    p.add_argument("--output-npy", required=True)
    p.add_argument(
        "--source",
        default="predicted",
        choices=["predicted", "gt", "mask3d"],
    )
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--max-scenes", type=int, default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()

    os.makedirs(osp.dirname(args.output_jsonl), exist_ok=True)
    os.makedirs(osp.dirname(args.output_npy), exist_ok=True)

    scenes = _iter_scenes(args.export_dir)
    if args.max_scenes > 0:
        scenes = scenes[: args.max_scenes]

    records: List[Dict[str, object]] = []
    embeddings: List[np.ndarray] = []
    missing_emb = 0
    invalid_name = 0
    read_fail = 0

    for scene_id in scenes:
        scene_dir = osp.join(args.export_dir, scene_id)
        for fn in _iter_instances(scene_dir):
            parsed = _parse_instance_name(fn)
            if parsed is None:
                invalid_name += 1
                continue
            object_id_local, label_name, score = parsed
            if score < args.min_score:
                continue
            emb_path = osp.join(args.emb_dir, scene_id, osp.splitext(fn)[0] + ".npy")
            if not osp.isfile(emb_path):
                missing_emb += 1
                continue
            ply_path = osp.join(scene_dir, fn)
            try:
                xyz = _read_ply_ascii_xyz(ply_path)
            except Exception:
                read_fail += 1
                continue
            emb = np.load(emb_path).reshape(-1).astype(np.float32)
            if emb.ndim != 1:
                continue
            mins = xyz.min(axis=0)
            maxs = xyz.max(axis=0)
            centroid = xyz.mean(axis=0).astype(np.float32)
            bbox_size = (maxs - mins).astype(np.float32)
            embedding_idx = len(embeddings)
            embeddings.append(emb)
            records.append(
                {
                    "scene_id": scene_id,
                    "object_id_local": object_id_local,
                    "label_name": label_name,
                    "score": float(score),
                    "centroid": centroid.tolist(),
                    "bbox_size": bbox_size.tolist(),
                    "height": float(bbox_size[2]),
                    "embedding_idx": embedding_idx,
                    "embedding_dim": int(emb.shape[0]),
                    "source": args.source,
                    "ply_path": ply_path,
                    "embedding_path": emb_path,
                }
            )

    if embeddings:
        arr = np.stack(embeddings, axis=0).astype(np.float32)
    else:
        arr = np.zeros((0, 0), dtype=np.float32)
    np.save(args.output_npy, arr)
    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "scenes": len(scenes),
                "objects": len(records),
                "missing_embedding": missing_emb,
                "invalid_name": invalid_name,
                "ply_read_fail": read_fail,
                "output_jsonl": args.output_jsonl,
                "output_npy": args.output_npy,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
