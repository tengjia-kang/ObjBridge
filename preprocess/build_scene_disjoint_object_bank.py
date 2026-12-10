#!/usr/bin/env python3
"""Build a split-scoped object bank from OneFormer3D exports.

OneFormer3D's historical export hook used the dataset row number as its output
directory. The current hook may use the ScanNet scene ID. Resolve either form
against the matching info PKL before writing the object index.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene_object_index import _iter_instances, _parse_instance_name, _read_ply_ascii_xyz


def scene_ids_from_info(path: Path) -> list[str]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    rows = payload.get("data_list", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"unsupported OneFormer3D info payload: {path}")
    ids = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid OneFormer3D data_list row")
        lidar = row.get("lidar_points", {})
        lidar_path = lidar.get("lidar_path", "") if isinstance(lidar, dict) else ""
        scene_id = Path(str(lidar_path)).stem
        if not scene_id.startswith("scene"):
            raise ValueError(f"cannot recover scene id from lidar path: {lidar_path!r}")
        ids.append(scene_id)
    return ids


def load_requested(path: Path) -> set[str]:
    if path.suffix == ".jsonl":
        return {str(json.loads(line)["scene_id"]) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("scene_ids", data.get("scenes", []))
    return {str(value) for value in data}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--emb-dir", required=True)
    parser.add_argument("--info-pkl", required=True)
    parser.add_argument("--scene-ids", required=True, help="JSON/JSONL containing only the current split's scenes")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-npy", required=True)
    parser.add_argument("--min-score", type=float, default=0.8)
    parser.add_argument("--source", default="oneformer3d_openshape")
    args = parser.parse_args()

    export_root, emb_root = Path(args.export_dir), Path(args.emb_dir)
    requested = load_requested(Path(args.scene_ids))
    all_scene_ids = scene_ids_from_info(Path(args.info_pkl))
    row_for_scene = {scene_id: row for row, scene_id in enumerate(all_scene_ids)}
    if len(row_for_scene) != len(all_scene_ids):
        raise ValueError("OneFormer3D info PKL contains duplicate scene IDs")
    absent = sorted(requested - set(row_for_scene))
    if absent:
        raise ValueError(f"{len(absent)} requested scenes are absent from info PKL, e.g. {absent[:5]}")

    records: list[dict] = []
    embeddings: list[np.ndarray] = []
    missing_embeddings: list[str] = []
    empty_scenes: list[str] = []
    for scene_id in sorted(requested):
        row_number = row_for_scene[scene_id]
        folders = [name for name in (scene_id, str(row_number)) if (export_root / name).is_dir()]
        if len(folders) != 1:
            issue = "ambiguous" if folders else "missing"
            raise ValueError(f"{issue} proposal export for {scene_id} under {export_root}")
        name = folders[0]
        scene_dir, emb_scene_dir = export_root / name, emb_root / name
        kept = 0
        for filename in _iter_instances(str(scene_dir)):
            parsed = _parse_instance_name(filename)
            if parsed is None:
                continue
            object_id, label, score = parsed
            if score < args.min_score:
                continue
            emb_path = emb_scene_dir / (Path(filename).stem + ".npy")
            if not emb_path.is_file():
                missing_embeddings.append(str(emb_path))
                continue
            xyz = _read_ply_ascii_xyz(str(scene_dir / filename))
            vector = np.load(emb_path).reshape(-1).astype(np.float32)
            if vector.ndim != 1:
                raise ValueError(f"invalid embedding: {emb_path}")
            index = len(embeddings)
            embeddings.append(vector)
            mins, maxs, centroid = xyz.min(axis=0), xyz.max(axis=0), xyz.mean(axis=0)
            records.append({"scene_id": scene_id, "object_id_local": object_id, "label_name": label,
                            "score": float(score), "centroid": centroid.astype(float).tolist(),
                            "bbox_size": (maxs - mins).astype(float).tolist(),
                            "height": float(maxs[2] - mins[2]), "embedding_idx": index,
                            "source": args.source, "oneformer_row": row_number,
                            "ply_path": str(scene_dir / filename), "embedding_path": str(emb_path)})
            kept += 1
        if kept == 0:
            empty_scenes.append(scene_id)
    if missing_embeddings:
        raise FileNotFoundError(f"missing {len(missing_embeddings)} object embeddings, e.g. {missing_embeddings[:3]}")
    if empty_scenes:
        raise ValueError(f"{len(empty_scenes)} scenes have no retained instances, e.g. {empty_scenes[:5]}")
    dims = {item.shape[0] for item in embeddings}
    if len(dims) != 1:
        raise ValueError(f"inconsistent object dimensions: {sorted(dims)}")
    output_jsonl, output_npy = Path(args.output_jsonl), Path(args.output_npy)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    np.save(output_npy, np.stack(embeddings).astype(np.float32))
    print(json.dumps({"scenes": len(requested), "objects": len(records), "embedding_dim": dims.pop(),
                      "output_jsonl": str(output_jsonl.resolve()), "output_npy": str(output_npy.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
