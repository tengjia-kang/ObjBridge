"""Freeze ordered query identities from independent canonical query records."""

import argparse
import json
from pathlib import Path

from objbridge.core import query_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    identities = []
    with args.canonical_queries.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                key, scene, digest = query_identity(json.loads(line))
                identities.append({"key": key, "scene_id": scene, "description_sha256": digest})
    keys = [item["key"] for item in identities]
    if not keys or not all(isinstance(key, str) and key for key in keys) or len(keys) != len(set(keys)):
        raise ValueError("expected nonempty and unique canonical query keys")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for item in identities:
            handle.write(json.dumps(item, separators=(",", ":")) + "\n")
    print(f"Wrote {len(keys)} query identities to {args.output}")


if __name__ == "__main__":
    main()
