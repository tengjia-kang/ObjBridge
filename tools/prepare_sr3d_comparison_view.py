#!/usr/bin/env python3
"""Create a read-only SceneDepict-compatible view of the SR3D split.

The comparison submodules encode the input format in their dataset name: the
``scenedepict`` branch expects a JSON list plus ``3D_Text_Retrv_*`` grid/pos
arrays.  SR3D has the same scene-level feature layout but uses JSONL and
``sr3d_*`` names.  This utility creates only small converted JSON files and
symlinks to the original feature arrays; it never duplicates the large NPY
files.  Training manifests record both the source SR3D root and this view.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


SPLITS = ("train", "val", "test")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"empty SR3D split: {path}")
    for index, row in enumerate(rows):
        if not str(row.get("scene_id", "")) or not str(row.get("description", "")):
            raise ValueError(f"missing scene_id/description at {path}:{index + 1}")
    return rows


def link(source: Path, destination: Path) -> None:
    source = source.resolve()
    if destination.is_symlink():
        if destination.resolve() == source:
            return
        raise FileExistsError(f"refusing to replace different symlink: {destination}")
    if destination.exists():
        raise FileExistsError(f"refusing to replace existing file: {destination}")
    destination.symlink_to(source)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--view-root", required=True)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    view_root = Path(args.view_root).resolve()
    view_root.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, object] = {
        "dataset": "sr3d",
        "loader_alias": "scenedepict",
        "source_root": str(source_root),
        "splits": {},
    }
    for split in SPLITS:
        rows = read_jsonl(source_root / f"sr3d_{split}.jsonl")
        scene_ids = list(dict.fromkeys(str(row["scene_id"]) for row in rows))
        grid = source_root / f"sr3d_grid_{split}.npy"
        pos = source_root / f"sr3d_pos_{split}.npy"
        grid_shape = tuple(np.load(grid, mmap_mode="r").shape)
        pos_shape = tuple(np.load(pos, mmap_mode="r").shape)
        if grid_shape != (len(scene_ids), 200, 1024) or pos_shape != (len(scene_ids), 200, 3):
            raise ValueError(
                f"SR3D {split} feature mismatch: scenes={len(scene_ids)}, grid={grid_shape}, pos={pos_shape}"
            )
        converted = view_root / f"3D_Text_Retrv_{split}_final_sorted.json"
        payload = [
            {"scene_id": str(row["scene_id"]), "description": str(row["description"]), "source_csv_row": row.get("source_csv_row")}
            for row in rows
        ]
        content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if converted.exists():
            if converted.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"existing converted file differs: {converted}")
        else:
            converted.write_text(content, encoding="utf-8")
        link(grid, view_root / f"3D_Text_Retrv_grid_{split}.npy")
        link(pos, view_root / f"3D_Text_Retrv_pos_{split}.npy")
        provenance["splits"][split] = {"queries": len(rows), "scenes": len(scene_ids), "grid_shape": grid_shape, "pos_shape": pos_shape}

    provenance_path = view_root / "SR3D_COMPATIBILITY_VIEW.json"
    serialized = json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    if provenance_path.exists() and provenance_path.read_text(encoding="utf-8") != serialized:
        raise FileExistsError(f"existing provenance differs: {provenance_path}")
    provenance_path.write_text(serialized, encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
