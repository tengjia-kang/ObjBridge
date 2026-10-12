#!/usr/bin/env python3
"""Create an anonymous exact-reproduction bundle from canonical local caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

DATASETS = ("scanrefer", "nr3d", "sr3d", "scenedepict")
METHODS = ("vsepp", "vse_infty", "chan", "esa", "rcl_sgraf", "crcl", "roma")
ENCODERS = ("bigru", "bert")
FORBIDDEN = (
    "/" + "home" + "/" + "ktj",
    "/" + "mnt" + "/" + "disk_sda" + "/" + "ktj",
    "/" + "mnt" + "/" + "newdisk" + "/" + "ktj",
    "kang" + "tengjia",
    "tengjia" + "-kang",
    "@" + "gmail.com",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def clean_metadata(source: Path, target: Path, checkpoint_id: str) -> None:
    value = json.loads(source.read_text(encoding="utf-8"))
    value["coarse_checkpoint"] = checkpoint_id
    value.pop("provenance_json", None)
    target.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def clean_results(source: Path, target: Path) -> None:
    value = json.loads(source.read_text(encoding="utf-8"))
    for row in value["records"]:
        row["coarse_checkpoint"] = f"released-checkpoints/{row['method']}-{row['encoder']}-{row['dataset']}"
        row.pop("summary", None)
    target.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def assert_anonymous(path: Path) -> None:
    if path.suffix not in {".json", ".jsonl", ".md", ".txt"}:
        return
    text = path.read_text(encoding="utf-8", errors="ignore").casefold()
    for marker in FORBIDDEN:
        if marker in text:
            raise ValueError(f"forbidden identity/path marker {marker!r} in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True, help="Canonical non-SceneDepict cache root")
    parser.add_argument("--focal-root", type=Path, required=True, help="Final focal-v1 SceneDepict cache root")
    parser.add_argument("--final-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS), help="Comma-separated dataset subset to copy")
    parser.add_argument("--methods", default=",".join(METHODS), help="Comma-separated retriever subset to copy")
    parser.add_argument("--finalize", action="store_true", help="Verify all cells and write manifest after copy chunks finish")
    args = parser.parse_args()
    selected_datasets = tuple(item.strip() for item in args.datasets.split(",") if item.strip())
    selected_methods = tuple(item.strip() for item in args.methods.split(",") if item.strip())
    if not selected_datasets or any(item not in DATASETS for item in selected_datasets):
        raise ValueError(f"invalid dataset subset: {args.datasets}")
    if not selected_methods or any(item not in METHODS for item in selected_methods):
        raise ValueError(f"invalid retriever subset: {args.methods}")
    args.output.mkdir(parents=True, exist_ok=True)
    result_target = args.output / "main" / "results" / "canonical_main_results.json"
    if not result_target.exists():
        result_target.parent.mkdir(parents=True, exist_ok=True)
        clean_results(args.final_report, result_target)
    for dataset in selected_datasets:
        source_root = args.focal_root if dataset == "scenedepict" else args.legacy_root
        for method in selected_methods:
            for encoder in ENCODERS:
                for split in ("val", "test"):
                    for view, target_view in (("full", "context"), ("target", "target")):
                        source = source_root / "caches" / dataset / method / encoder / f"{split}_{view}.jsonl"
                        target = args.output / "main" / "caches" / dataset / method / encoder / f"{split}_{target_view}.jsonl"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if not target.exists():
                            shutil.copyfile(source, target)
                        meta_source = source.with_suffix(".metadata.json")
                        meta_target = target.with_suffix(".metadata.json")
                        if not meta_target.exists():
                            clean_metadata(meta_source, meta_target, f"released-checkpoints/{method}-{encoder}-{dataset}")
    if not args.finalize:
        print(json.dumps({"copied_datasets": selected_datasets, "copied_retrievers": selected_methods, "output": str(args.output)}, indent=2))
        return
    files, cells = [], []
    for dataset in DATASETS:
        for method in METHODS:
            for encoder in ENCODERS:
                cell = {"dataset": dataset, "retriever": method, "encoder": encoder, "files": []}
                for split in ("val", "test"):
                    for view in ("context", "target"):
                        for suffix in (".jsonl", ".metadata.json"):
                            path = args.output / "main" / "caches" / dataset / method / encoder / f"{split}_{view}{suffix}"
                            if not path.is_file():
                                raise ValueError(f"missing copied artifact: {path}")
                            relative = path.relative_to(args.output).as_posix()
                            files.append({"path": relative, "sha256": digest(path)})
                            cell["files"].append(relative)
                cells.append(cell)
    result = result_target
    files.append({"path": result.relative_to(args.output).as_posix(), "sha256": digest(result)})
    for path in args.output.rglob("*"):
        assert_anonymous(path)
    manifest = {"schema_version": "1.0", "release": "objbridge-level1-anonymous-v1", "cells": cells, "files": files}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(cells), "files": len(files), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
