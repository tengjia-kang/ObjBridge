"""Shared canonical coarse-export contract for comparison retrievers."""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate_target_embedding_indices(path: str | Path) -> dict[str, int]:
    """Ensure a structured-query manifest can drive target-level HOAR scoring."""
    rows = read_jsonl(path)
    missing: list[str] = []
    targets = 0
    for row_index, row in enumerate(rows):
        query_key = str(row.get("query_uid", row.get("key", row_index)))
        target_objects = [
            obj for obj in row.get("objects", [])
            if isinstance(obj, Mapping) and obj.get("role") == "target"
        ]
        targets += len(target_objects)
        if not target_objects or any(not isinstance(obj.get("embedding_idx"), int) for obj in target_objects):
            missing.append(query_key)
    if missing:
        sample = ", ".join(missing[:3])
        raise ValueError(
            f"query manifest is missing target embedding_idx for {len(missing)}/{len(rows)} rows "
            f"(for example: {sample}). Use the structured '*_with_emb.jsonl' manifest."
        )
    return {"queries": len(rows), "targets": targets}


def normalized_caption(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def query_text(row: Mapping[str, Any]) -> str:
    for key in ("description", "query", "raw_query", "text", "caption"):
        if row.get(key):
            return str(row[key])
    raise ValueError(f"query has no text field: {row.get('query_uid', row.get('key'))}")


def _caption_key(scene_id: object, caption: object) -> tuple[str, str]:
    return str(scene_id), normalized_caption(caption)


def align_query_rows(
    queries: Sequence[Mapping[str, Any]],
    captions: Sequence[object],
    caption_scene_ids: Sequence[str],
) -> tuple[list[int], int]:
    """Align a HOAR query manifest to a retriever caption order, preserving duplicates."""
    if len(captions) != len(caption_scene_ids):
        raise ValueError("captions and caption_scene_ids must have equal length")
    available: dict[tuple[str, str], deque[int]] = defaultdict(deque)
    canonical: dict[tuple[str, str], int] = {}
    for index, (scene_id, caption) in enumerate(zip(caption_scene_ids, captions)):
        key = _caption_key(scene_id, caption)
        available[key].append(index)
        canonical.setdefault(key, index)
    indices: list[int] = []
    reused = 0
    for row in queries:
        key = _caption_key(row.get("scene_id"), query_text(row))
        if available[key]:
            indices.append(available[key].popleft())
        elif key in canonical:
            indices.append(canonical[key])
            reused += 1
        else:
            raise ValueError(f"query is absent from retriever validation set: {key}")
    return indices, reused


def scene_metrics(scores: np.ndarray, target_scene_indices: Sequence[int]) -> dict[str, float]:
    ranks: list[int] = []
    for row, target in zip(np.asarray(scores), target_scene_indices):
        ordering = np.argsort(-row, kind="stable")
        ranks.append(int(np.where(ordering == int(target))[0][0]) + 1)
    count = max(len(ranks), 1)
    return {
        "queries": len(ranks),
        **{f"R@{k}": 100.0 * sum(rank <= k for rank in ranks) / count for k in (1, 5, 10, 30, 50)},
        "MRR": float(sum(1.0 / rank for rank in ranks) / count),
    }


def export_coarse_jsonl(
    *,
    method: str,
    checkpoint: str | Path,
    dataset: str,
    text_encoder: str,
    query_jsonl: str | Path,
    output_jsonl: str | Path,
    metadata_json: str | Path,
    captions: Sequence[object],
    caption_scene_ids: Sequence[str],
    feature_scene_ids: Sequence[str],
    caption_by_scene_scores: np.ndarray,
    top_k: int,
) -> dict[str, Any]:
    """Write the one-query-per-row coarse format consumed by HOAR rerank tools."""
    queries = read_jsonl(query_jsonl)
    scores = np.asarray(caption_by_scene_scores, dtype=np.float32)
    if scores.shape != (len(captions), len(feature_scene_ids)):
        raise ValueError(
            "score shape must be (captions, scenes); "
            f"got {scores.shape}, expected {(len(captions), len(feature_scene_ids))}"
        )
    query_indices, reused = align_query_rows(queries, captions, caption_scene_ids)
    scene_to_index = {str(scene_id): index for index, scene_id in enumerate(feature_scene_ids)}
    rows: list[dict[str, Any]] = []
    for query, caption_index in zip(queries, query_indices):
        ordered = np.argsort(-scores[caption_index], kind="stable")[:top_k]
        rows.append({
            "direction": "t2i",
            "key": query["key"],
            "query_uid": query.get("query_uid", query["key"]),
            "raw_key": query.get("raw_key"),
            "scene_id": str(query["scene_id"]),
            "description": query_text(query),
            "source": f"{method.lower()}_scene_level",
            "dataset": dataset,
            "text_encoder": text_encoder,
            "checkpoint": str(Path(checkpoint).resolve()),
            "candidates": [
                {"scene_id": str(feature_scene_ids[int(scene_index)]), "score": float(scores[caption_index, scene_index])}
                for scene_index in ordered
            ],
        })
    target_indices = [scene_to_index[str(query["scene_id"])] for query in queries]
    aligned_scores = scores[np.asarray(query_indices, dtype=np.int64)]
    metadata = {
        "method": method,
        "checkpoint": str(Path(checkpoint).resolve()),
        "dataset": dataset,
        "text_encoder": text_encoder,
        "queries": len(rows),
        "scenes": len(feature_scene_ids),
        "top_k": int(top_k),
        "metrics": scene_metrics(aligned_scores, target_indices),
        "reused_caption_rows": reused,
        "output_jsonl": str(Path(output_jsonl).resolve()),
    }
    target = Path(output_jsonl)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata_path = Path(metadata_json)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata
