#!/usr/bin/env python3
"""Rewrite coarse JSONL keys to a canonical manifest after strict row alignment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-jsonl", required=True)
    parser.add_argument("--queries-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    args = parser.parse_args()
    coarse, queries = read(Path(args.coarse_jsonl)), read(Path(args.queries_jsonl))
    if len(coarse) != len(queries):
        raise ValueError(f"row count mismatch: coarse={len(coarse)}, queries={len(queries)}")
    rows = []
    for index, (record, query) in enumerate(zip(coarse, queries)):
        if str(record.get("scene_id") or "") != str(query.get("scene_id") or ""):
            raise ValueError(f"scene mismatch at row {index}")
        if str(record.get("description") or "") != str(query.get("description") or ""):
            raise ValueError(f"description mismatch at row {index}")
        rows.append({**record, "legacy_key": record.get("key"), "key": query["key"], "query_uid": query["query_uid"]})
    output = Path(args.output_jsonl); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(output.resolve())}))


if __name__ == "__main__":
    main()
