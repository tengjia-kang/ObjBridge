"""Hash a rebuilt cache bundle after the canonical query and gallery files are in place."""

import argparse
import json
from pathlib import Path

from objbridge.cache_manifest import checked_path, required_paths, sha256_file, valid_protocol
from objbridge.core import DATASETS, ENCODERS, METHODS, select_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--encoder", choices=ENCODERS)
    args = parser.parse_args()
    if not valid_protocol(args.protocol):
        parser.error("use a protocol ID containing letters, digits, dots, underscores or hyphens")
    cells = select_cells(args.dataset, args.method, args.encoder)
    entries = [
        {"path": name, "sha256": sha256_file(checked_path(args.root, name))}
        for name in required_paths(cells)
    ]
    manifest = {"schema_version": 1, "protocol": args.protocol, "files": entries}
    path = args.root / "manifest.json"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {path} with {len(entries)} input hashes")


if __name__ == "__main__":
    main()
