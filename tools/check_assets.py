"""Verify the file inventory and SHA-256 checksums for an external resource."""

import argparse
import json
from pathlib import Path

from objbridge.cache_manifest import checked_path, file_hashes, read_manifest, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/resources.json"),
                        help="Resource inventory or standalone cache manifest")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--resource", default="main-caches")
    args = parser.parse_args()
    inventory = json.loads(args.manifest.read_bytes())

    if "resources" in inventory:
        resource = next((r for r in inventory["resources"] if r["id"] == args.resource), None)
        if resource is None:
            raise ValueError(f"unknown resource ID: {args.resource}")
        if resource.get("manifest"):
            protocol, hashes = read_manifest(checked_path(args.manifest.parent, resource["manifest"]))
            if protocol != resource.get("protocol"):
                raise ValueError("resource inventory and cache manifest disagree on protocol")
        elif resource.get("files"):
            hashes = file_hashes(resource["files"])
        else:
            raise ValueError(f"{args.resource}: file manifest pending upload; see docs/ASSETS.md")
    else:
        _, hashes = read_manifest(args.manifest)

    for name, expected in hashes.items():
        if sha256_file(checked_path(args.root, name)) != expected:
            raise ValueError(f"{name}: SHA-256 mismatch")
    print(f"Validated {len(hashes)} files for {args.resource}")


if __name__ == "__main__":
    main()
