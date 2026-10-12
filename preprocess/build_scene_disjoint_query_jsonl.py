#!/usr/bin/env python3
"""Create canonical query JSONL files for scene-disjoint val/test evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", required=True, choices=("scanrefer", "nr3d", "3dllm", "scenedepict", "sr3d"))
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--output-jsonl", required=True)
    args = parser.parse_args()
    root = Path(args.data_root)
    if args.dataset in {"scanrefer", "nr3d", "sr3d"}:
        source = root / f"{args.dataset}_{args.split}.jsonl"
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        normalized = [
            {"key": f"{args.dataset}:{index:06d}", "query_uid": f"{args.dataset}:{index:06d}",
             "scene_id": str(row.get("scan_id") or row["scene_id"]), "description": str(row["description"])}
            for index, row in enumerate(rows)
        ]
    elif args.dataset == "scenedepict":
        source = root / f"3D_Text_Retrv_{args.split}_final_sorted.json"
        rows = json.loads(source.read_text(encoding="utf-8"))
        normalized = [
            {"key": f"scenedepict:{index:06d}", "query_uid": f"scenedepict:{index:06d}",
             "scene_id": str(row["scene_id"]), "description": str(row["description"])}
            for index, row in enumerate(rows)
        ]
    else:
        source = root / f"3d_llm_scene_description_{args.split}_sorted.json"
        rows = json.loads(source.read_text(encoding="utf-8"))
        normalized = [
            {"key": f"3dllm:{index:06d}", "query_uid": f"3dllm:{index:06d}",
             "scene_id": str(row["scene_id"]), "description": str(row["answers"][0])}
            for index, row in enumerate(rows)
        ]
    output = Path(args.output_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in normalized), encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), "queries": len(normalized), "source": str(source.resolve())}))


if __name__ == "__main__":
    main()
