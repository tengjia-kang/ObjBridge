#!/usr/bin/env python3
"""Build a reproducible scene-disjoint train/val/test RoMa data root.

The original RoMa ``val`` split is copied as immutable ``test``.  A validation
split is sampled from the original ``train`` scenes; JSON rows and feature rows
are emitted in the same explicit scene order and recorded in manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SEED = 20260720


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def ordered_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def scene_id(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if key == "scan_id" and not value:
        value = row.get("scene_id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"missing scene key {key!r}: {row}")
    return value


def group_rows(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[scene_id(row, key)].append(row)
    return grouped


def select_val(scenes: list[str], count: int, seed: int) -> set[str]:
    if not 0 < count < len(scenes):
        raise ValueError(f"validation count must be in (0, {len(scenes)}), got {count}")
    return set(random.Random(seed).sample(scenes, count))


def emit_split(
    *, output: Path, dataset: str, split: str, scene_order: list[str], rows: list[dict[str, Any]],
    key: str, feature_rows: np.ndarray, position_rows: np.ndarray, grid_name: str, pos_name: str,
    text_name: str, text_format: str, source_split: str, source_rows: dict[str, int], source_npy: Path,
    source_pos: Path,
) -> dict[str, Any]:
    grouped = group_rows(rows, key)
    if set(scene_order) != set(grouped):
        raise ValueError(f"{dataset}/{split}: feature and text scene sets differ")
    emitted_rows = [row for sid in scene_order for row in grouped[sid]]
    if text_format == "jsonl":
        write_jsonl(output / text_name.format(split=split), emitted_rows)
    else:
        write_json(output / text_name.format(split=split), emitted_rows)
    np.save(output / grid_name.format(split=split), feature_rows)
    np.save(output / pos_name.format(split=split), position_rows)
    manifest_rows = [
        {
            "scene_id": sid, "npy_row": index, "source_split": source_split,
            "source_npy_row": source_rows[sid], "descriptions": len(grouped[sid]),
        }
        for index, sid in enumerate(scene_order)
    ]
    manifest_path = output / "manifests" / f"{dataset}_{split}_scene_to_row.json"
    write_json(manifest_path, manifest_rows)
    return {
        "scenes": len(scene_order), "descriptions": len(emitted_rows),
        "grid": grid_name.format(split=split), "pos": pos_name.format(split=split),
        "text": text_name.format(split=split), "manifest": str(manifest_path.relative_to(output)),
        "source_grid_sha256": sha256(source_npy), "source_pos_sha256": sha256(source_pos),
    }


def source_bundle(root: Path, *, text: str, text_format: str, key: str, grid: str, pos: str) -> dict[str, Any]:
    rows = read_jsonl(root / text) if text_format == "jsonl" else read_json(root / text)
    scenes = ordered_unique([scene_id(row, key) for row in rows])
    features = np.load(root / grid, mmap_mode="r")
    positions = np.load(root / pos, mmap_mode="r")
    if len(scenes) != len(features) or positions.shape[0] != len(features):
        raise ValueError(f"alignment failure for {text}: {len(scenes)} scenes, {features.shape}, {positions.shape}")
    return {
        "rows": rows, "scenes": scenes, "features": features, "positions": positions,
        "index": {sid: i for i, sid in enumerate(scenes)}, "grid_path": root / grid, "pos_path": root / pos,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("RoMa/data"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true", help="Allow writing into an existing empty output root.")
    args = parser.parse_args()
    source, output = args.source_root.resolve(), args.output_root.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.exists() and any(output.iterdir()) and not args.force:
        raise FileExistsError(f"output root is not empty: {output}; use a new path")
    (output / "manifests").mkdir(parents=True, exist_ok=True)

    scan_train = source_bundle(source, text="scanrefer_train.jsonl", text_format="jsonl", key="scene_id", grid="pt2vec_200_random_train.npy", pos="pt2vec_200_random_pos_train.npy")
    scan_test = source_bundle(source, text="scanrefer_val.jsonl", text_format="jsonl", key="scene_id", grid="pt2vec_200_random_val.npy", pos="pt2vec_200_random_pos_val.npy")
    nr_train_rows = read_jsonl(source / "nr3d_train.jsonl")
    nr_test_rows = read_jsonl(source / "nr3d_val.jsonl")
    nr_train_scenes = ordered_unique([scene_id(row, "scan_id") for row in nr_train_rows])
    nr_test_scenes = ordered_unique([scene_id(row, "scan_id") for row in nr_test_rows])
    if nr_train_scenes != scan_train["scenes"] or nr_test_scenes != scan_test["scenes"]:
        raise ValueError("Nr3D must have the same ordered ScanNet scene pool as ScanRefer for this shared split")
    scan_val_set = select_val(scan_train["scenes"], 84, args.seed)

    depict_train = source_bundle(source, text="3D_Text_Retrv_train_final_sorted.json", text_format="json", key="scene_id", grid="3D_Text_Retrv_grid_train.npy", pos="3D_Text_Retrv_pos_train.npy")
    depict_test = source_bundle(source, text="3D_Text_Retrv_val_final_sorted.json", text_format="json", key="scene_id", grid="3D_Text_Retrv_grid_val.npy", pos="3D_Text_Retrv_pos_val.npy")
    depict_val_set = select_val(depict_train["scenes"], 85, args.seed + 1)

    llm_train = source_bundle(source, text="3d_llm_scene_description_train_sorted.json", text_format="json", key="scene_id", grid="3d_llm_grid_train.npy", pos="3d_llm_pos_train.npy")
    llm_test = source_bundle(source, text="3d_llm_scene_description_val_sorted.json", text_format="json", key="scene_id", grid="3d_llm_grid_val.npy", pos="3d_llm_pos_val.npy")
    llm_val_set = select_val(llm_train["scenes"], 68, args.seed + 2)

    report: dict[str, Any] = {"protocol": "scene_disjoint_v1", "seed": args.seed, "source_root": str(source), "datasets": {}}

    def split_bundle(name: str, train: dict[str, Any], test: dict[str, Any], val_set: set[str], rows: list[dict[str, Any]], key: str, grid: str, pos: str, text: str, fmt: str) -> None:
        details = {}
        for split, predicate, bundle, source_split in (
            ("train", lambda sid: sid not in val_set, train, "train"),
            ("val", lambda sid: sid in val_set, train, "train"),
            ("test", lambda sid: True, test, "val"),
        ):
            order = [sid for sid in bundle["scenes"] if predicate(sid)]
            selected_rows = rows if split != "test" else test["rows"]
            if split != "test":
                selected_rows = [row for row in rows if predicate(scene_id(row, key))]
            indices = [bundle["index"][sid] for sid in order]
            details[split] = emit_split(
                output=output, dataset=name, split=split, scene_order=order, rows=selected_rows, key=key,
                feature_rows=np.asarray(bundle["features"])[indices], position_rows=np.asarray(bundle["positions"])[indices],
                grid_name=grid, pos_name=pos, text_name=text, text_format=fmt, source_split=source_split,
                source_rows=bundle["index"], source_npy=bundle["grid_path"], source_pos=bundle["pos_path"],
            )
        report["datasets"][name] = details

    split_bundle("scanrefer", scan_train, scan_test, scan_val_set, scan_train["rows"], "scene_id", "pt2vec_200_random_{split}.npy", "pt2vec_200_random_pos_{split}.npy", "scanrefer_{split}.jsonl", "jsonl")
    # Share the geometry row order, but retain Nr3D's own text on every split.
    nr_train = dict(scan_train, rows=nr_train_rows)
    nr_test = dict(scan_test, rows=nr_test_rows)
    split_bundle("nr3d", nr_train, nr_test, scan_val_set, nr_train_rows, "scan_id", "pt2vec_200_random_{split}.npy", "pt2vec_200_random_pos_{split}.npy", "nr3d_{split}.jsonl", "jsonl")
    split_bundle("scenedepict", depict_train, depict_test, depict_val_set, depict_train["rows"], "scene_id", "3D_Text_Retrv_grid_{split}.npy", "3D_Text_Retrv_pos_{split}.npy", "3D_Text_Retrv_{split}_final_sorted.json", "json")
    split_bundle("3dllm", llm_train, llm_test, llm_val_set, llm_train["rows"], "scene_id", "3d_llm_grid_{split}.npy", "3d_llm_pos_{split}.npy", "3d_llm_scene_description_{split}_sorted.json", "json")
    write_json(output / "splits.json", report)
    lines = ["# Scene-disjoint RoMa split report", "", f"Seed: `{args.seed}`", "", "| Dataset | Train scenes | Val scenes | Test scenes |", "|---|---:|---:|---:|"]
    for name, details in report["datasets"].items():
        lines.append(f"| {name} | {details['train']['scenes']} | {details['val']['scenes']} | {details['test']['scenes']} |")
    (output / "split_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
