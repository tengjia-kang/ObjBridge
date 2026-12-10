#!/usr/bin/env python3
"""Build target-only HOAR queries from canonical scene-disjoint queries and Qwen parses.

The input manifest is deliberately the source of truth for query keys.  Qwen
outputs are joined by ``meta.query_uid`` (propagated by parse_scanrefer_with_llm)
so duplicate descriptions never silently receive another query's parse.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def target_from_parse(record: dict, description: str) -> tuple[dict, bool, str]:
    parsed = record.get("parsed") if record.get("status") == "ok" else None
    objects = parsed.get("objects", []) if isinstance(parsed, dict) else []
    if isinstance(objects, list):
        for obj in objects:
            if isinstance(obj, dict) and str(obj.get("phrase") or "").strip():
                phrase = str(obj["phrase"]).strip()
                attrs = obj.get("attrs", [])
                return {"id": "t0", "role": "target", "phrase": phrase,
                        "attrs": [str(v) for v in attrs] if isinstance(attrs, list) else []}, False, "ok"
    # Fallback uses the original description and is explicitly recorded.
    return {"id": "t0", "role": "target", "phrase": description.strip(), "attrs": []}, True, str(record.get("status") or "fallback")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries-jsonl", required=True)
    parser.add_argument("--parse-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--strict", action="store_true", help="fail if a query has no Qwen record")
    args = parser.parse_args()
    queries = read_jsonl(Path(args.queries_jsonl))
    parses = read_jsonl(Path(args.parse_jsonl))
    parsed_with_uid = [
        row for row in parses
        if isinstance(row.get("meta"), dict) and (row.get("meta") or {}).get("query_uid")
    ]
    if len(parsed_with_uid) != len(parses):
        # Old parse files do not have UID metadata.  They cannot be used for a
        # formal scene-disjoint run because the join would be ambiguous.
        missing = len(parses) - len(parsed_with_uid)
        if missing:
            raise ValueError(f"{missing} parse records lack meta.query_uid; regenerate parses with the current parser")
    # Resume can append a replacement record after an interrupted run. Prefer
    # the latest successful parse for a UID; otherwise retain the latest row.
    by_uid: dict[str, dict] = {}
    for row in parsed_with_uid:
        uid = str((row.get("meta") or {}).get("query_uid"))
        previous = by_uid.get(uid)
        if previous is None or row.get("status") == "ok" or previous.get("status") != "ok":
            by_uid[uid] = row
    output, absent = [], []
    for query in queries:
        key = str(query["key"])
        parsed = by_uid.get(str(query.get("query_uid") or key))
        if parsed is None:
            absent.append(key)
            parsed = {"status": "missing_parse"}
        target, fallback, status = target_from_parse(parsed, str(query.get("description") or ""))
        output.append({
            **query, "target_phrase": target["phrase"], "target_object_name": target["phrase"],
            "target_attrs": target["attrs"], "objects": [target], "parse_status": status,
            "parse_fallback": fallback, "parse_stage": (parsed.get("meta") or {}).get("parse_stage"),
            "parse_recovered": bool((parsed.get("meta") or {}).get("parse_recovered", False)),
            "parse_attempts": int((parsed.get("meta") or {}).get("parse_attempts", 0) or 0),
        })
    if absent and args.strict:
        raise ValueError(f"missing Qwen parses for {len(absent)} queries, e.g. {absent[:5]}")
    write_jsonl(Path(args.output_jsonl), output)
    print(json.dumps({"queries": len(output), "missing_parses": len(absent),
                      "fallbacks": sum(bool(row["parse_fallback"]) for row in output),
                      "output": str(Path(args.output_jsonl).resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
