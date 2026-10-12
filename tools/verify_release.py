#!/usr/bin/env python3
"""Validate the anonymous Level-1 release repository and artifact bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from objbridge.core import DATASETS, ENCODERS, METHODS

FORBIDDEN = (
    "/" + "home" + "/" + "ktj",
    "/" + "mnt" + "/" + "disk_sda" + "/" + "ktj",
    "/" + "mnt" + "/" + "newdisk" + "/" + "ktj",
    "kang" + "tengjia",
    "tengjia" + "-kang",
    "@" + "gmail.com",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--anonymous", action="store_true", help="Also enforce anonymous submission identity checks")
    args = parser.parse_args()
    manifest_path = args.artifacts / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {(dataset, method, encoder) for dataset in DATASETS for method in METHODS for encoder in ENCODERS}
    if len(manifest["cells"]) != 56 or {(item["dataset"], item["retriever"], item["encoder"]) for item in manifest["cells"]} != expected:
        raise ValueError("artifact manifest does not contain the expected 56 unique configurations")
    for item in manifest["files"]:
        path = args.artifacts / item["path"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise ValueError(f"checksum mismatch: {path}")
    text_suffixes = {".py", ".sh", ".md", ".json", ".jsonl", ".yaml", ".yml", ".cff", ".txt"}
    for root in ((args.repo, args.artifacts) if args.anonymous else ()):

        for path in root.rglob("*"):
            if ".git" in path.parts or "third_party" in path.parts or not path.is_file() or path.suffix.lower() not in text_suffixes:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore").casefold()
            for forbidden in FORBIDDEN:
                if forbidden in text:
                    raise ValueError(f"anonymous-release violation {forbidden!r}: {path}")
    print(json.dumps({"status": "pass", "cells": 56, "files": len(manifest["files"])}, indent=2))


if __name__ == "__main__":
    main()
