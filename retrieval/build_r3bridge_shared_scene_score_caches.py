#!/usr/bin/env python3
"""Build 14 R3Bridge caches from one shared all-scene similarity matrix."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


METHODS = ("vsepp", "vse_infty", "chan", "esa", "rcl_sgraf", "crcl", "roma")
ENCODERS = ("bigru", "bert")


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shared_scores(
    scene_jsonl: Path,
    scene_npy: Path,
    query_jsonl: Path,
    query_npy: Path,
) -> tuple[list[dict], list[str], np.ndarray]:
    query_rows = jsonl(query_jsonl)
    queries = np.asarray(np.load(query_npy), dtype=np.float32)
    if len(query_rows) != len(queries):
        raise ValueError("query records and embeddings differ")
    if queries.ndim != 2 or not np.isfinite(queries).all():
        raise ValueError("invalid query embeddings")
    if len({row['key'] for row in query_rows}) != len(query_rows):
        raise ValueError("duplicate query keys")
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    scene_rows = jsonl(scene_jsonl)
    bank = np.asarray(np.load(scene_npy), dtype=np.float32)
    if bank.ndim != 2 or bank.shape[1] != queries.shape[1] or not np.isfinite(bank).all():
        raise ValueError("invalid or incompatible object embeddings")
    indices = [int(row['embedding_idx']) for row in scene_rows]
    if len(indices) != len(set(indices)) or any(i < 0 or i >= len(bank) for i in indices):
        raise ValueError("invalid or duplicate object embedding indices")
    bank /= np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-12)
    by_scene: dict[str, list[int]] = {}
    scenes = []
    for row in scene_rows:
        scene = str(row["scene_id"])
        if scene not in by_scene:
            by_scene[scene] = []
            scenes.append(scene)
        by_scene[scene].append(int(row["embedding_idx"]))
    scores = np.empty((len(queries), len(scenes)), dtype=np.float32)
    for column, scene in enumerate(scenes):
        scores[:, column] = (queries @ bank[np.asarray(by_scene[scene])].T).max(axis=1)
    return query_rows, scenes, scores


def build_one(
    coarse_path: Path,
    output_path: Path,
    query_rows: list[dict],
    scenes: list[str],
    scores: np.ndarray,
) -> dict:
    coarse_rows = jsonl(coarse_path)
    if len(coarse_rows) != len(query_rows):
        raise ValueError(f"{coarse_path}: coarse/query row counts differ")
    scene_index = {scene: column for column, scene in enumerate(scenes)}
    output_rows = []
    candidate_count = len(scenes)
    for query_index, (coarse, query) in enumerate(zip(coarse_rows, query_rows)):
        if str(coarse["key"]) != str(query["key"]):
            raise ValueError(f"{coarse_path}: coarse/query key mismatch")
        if str(coarse.get("scene_id") or coarse.get("gt_scene_id") or "") != str(query.get("scene_id") or ""):
            raise ValueError(f"{coarse_path}: ground-truth scene alignment differs")
        if coarse.get("description") != query.get("description"):
            raise ValueError(f"{coarse_path}: canonical query description differs for {query['key']}")
        candidates = coarse["candidates"]
        candidate_scenes = [str(item["scene_id"]) for item in candidates]
        if len(candidates) != candidate_count or set(candidate_scenes) != set(scenes):
            raise ValueError(
                f"{coarse_path}: candidates do not equal the {candidate_count}-scene bank"
            )
        output_rows.append(
            {
                "key": str(query["key"]),
                "gt_scene_id": str(coarse.get("scene_id") or query.get("scene_id") or ""),
                "description": str(query.get("description") or ""),
                "target_phrase": str(query.get("target_phrase") or ""),
                "target_attrs": list(query.get("target_attrs") or []),
                "parse_status": query.get("parse_status"),
                "parse_stage": query.get("parse_stage"),
                "parse_recovered": bool(query.get("parse_recovered", False)),
                "parse_attempts": int(query.get("parse_attempts", 0) or 0),
                "parse_fallback": bool(query.get("parse_fallback", False)),
                "candidates": [
                    {
                        "scene_id": scene,
                        "coarse_rank": rank_number,
                        "coarse_score": float(candidate["score"]),
                        "target_score": float(scores[query_index, scene_index[scene]]),
                    }
                    for rank_number, (scene, candidate) in enumerate(
                        zip(candidate_scenes, candidates), start=1
                    )
                ],
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    return {
        "queries": len(output_rows),
        "scenes": candidate_count,
        "candidate_count": candidate_count,
        "candidate_scope": "all_split_scenes",
        "coarse_checkpoint": coarse_rows[0].get("checkpoint"),
        "coarse_jsonl": str(coarse_path.resolve()),
        "coarse_sha256": sha256(coarse_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("scanrefer", "scenedepict", "sr3d", "nr3d"), required=True)
    parser.add_argument("--gallery-json", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--encoder", choices=ENCODERS)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--view", choices=("full", "target"), required=True)
    parser.add_argument("--coarse-root", type=Path, required=True)
    parser.add_argument("--scene-jsonl", type=Path, required=True)
    parser.add_argument("--scene-npy", type=Path, required=True)
    parser.add_argument("--query-jsonl", type=Path, required=True)
    parser.add_argument("--query-npy", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    query_rows, scenes, scores = shared_scores(
        args.scene_jsonl, args.scene_npy, args.query_jsonl, args.query_npy
    )
    gallery = json.loads(args.gallery_json.read_text())
    if not gallery or len(gallery) != len(set(gallery)) or set(gallery) != set(scenes):
        raise ValueError("object bank must cover exactly the declared gallery; empty scenes are not silently dropped")
    gallery_out = args.output_root / "galleries" / args.dataset / f"{args.split}.json"
    gallery_out.parent.mkdir(parents=True, exist_ok=True)
    if gallery_out.exists() and json.loads(gallery_out.read_text()) != gallery:
        raise ValueError("existing gallery differs")
    gallery_out.write_text(json.dumps(gallery, indent=2)+"\n")
    shared_path = (
        args.output_root
        / "shared_scores"
        / args.dataset
        / args.split
        / f"{args.view}_max.npy"
    )
    shared_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(shared_path, scores)
    records = []
    for method in ([args.method] if args.method else METHODS):
        for encoder in ([args.encoder] if args.encoder else ENCODERS):
            coarse = (
                args.coarse_root
                / args.dataset
                / method
                / encoder
                / args.split
                / "ranking.jsonl"
            )
            output = (
                args.output_root
                / "caches"
                / args.dataset
                / method
                / encoder
                / f"{args.split}_{args.view}.jsonl"
            )
            metadata = build_one(coarse, output, query_rows, scenes, scores)
            metadata.update(
                {
                    "dataset": args.dataset,
                    "split": args.split,
                    "view": args.view,
                    "shared_score_matrix": str(shared_path.resolve()),
                    "scene_jsonl": str(args.scene_jsonl.resolve()),
                    "scene_npy": str(args.scene_npy.resolve()),
                    "query_jsonl": str(args.query_jsonl.resolve()),
                    "query_npy": str(args.query_npy.resolve()),
                }
            )
            output.with_suffix(".metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            records.append(metadata)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "split": args.split,
                "view": args.view,
                "queries": len(query_rows),
                "scenes": len(scenes),
                "caches": len(records),
                "shared_score_matrix": str(shared_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
