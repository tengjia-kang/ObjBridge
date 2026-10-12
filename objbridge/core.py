"""Exact raw-score ObjBridge evaluation from released score caches."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATASETS = ("scanrefer", "nr3d", "sr3d", "scenedepict")
METHODS = ("vsepp", "vse_infty", "chan", "esa", "rcl_sgraf", "crcl", "roma")
ENCODERS = ("bigru", "bert")
METRICS = ("R@1", "R@5", "R@10", "Rsum", "MRR")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def combine_views(full_path: Path, target_path: Path) -> list[dict]:
    full, target = read_jsonl(full_path), read_jsonl(target_path)
    if len(full) != len(target):
        raise ValueError(f"view query count mismatch: {full_path} / {target_path}")
    rows = []
    for left, right in zip(full, target):
        if (left["key"], left["gt_scene_id"]) != (right["key"], right["gt_scene_id"]):
            raise ValueError(f"query alignment mismatch: {left['key']}")
        if len(left["candidates"]) != len(right["candidates"]):
            raise ValueError(f"candidate count mismatch: {left['key']}")
        candidates = []
        for full_item, target_item in zip(left["candidates"], right["candidates"]):
            identity = ("scene_id", "coarse_rank", "coarse_score")
            if any(full_item[key] != target_item[key] for key in identity):
                raise ValueError(f"candidate alignment mismatch: {left['key']}")
            candidates.append({
                "scene_id": full_item["scene_id"],
                "coarse_rank": int(full_item["coarse_rank"]),
                "coarse_score": float(full_item["coarse_score"]),
                "context_score": float(full_item["target_score"]),
                "target_score": float(target_item["target_score"]),
            })
        rows.append({"key": left["key"], "gt_scene_id": left["gt_scene_id"], "candidates": candidates})
    return rows


def ranks(rows: list[dict], alpha: float) -> np.ndarray:
    output = np.empty(len(rows), dtype=np.int64)
    for index, row in enumerate(rows):
        candidates = row["candidates"]
        score = np.asarray([
            (1.0 - alpha) * item["coarse_score"]
            + alpha * 0.5 * (item["context_score"] + item["target_score"])
            for item in candidates
        ])
        coarse_rank = np.asarray([item["coarse_rank"] for item in candidates])
        order = np.lexsort((coarse_rank, -score))
        gt_positions = [position for position, candidate_index in enumerate(order, start=1)
                        if candidates[int(candidate_index)]["scene_id"] == row["gt_scene_id"]]
        if len(gt_positions) != 1:
            raise ValueError(f"ground-truth scene is absent or duplicated: {row['key']}")
        output[index] = gt_positions[0]
    return output


def metrics(rank_values: np.ndarray) -> dict[str, float]:
    if rank_values.size == 0:
        raise ValueError("cannot score empty rankings")
    value = {
        "queries": int(rank_values.size),
        "R@1": float(np.mean(rank_values <= 1) * 100.0),
        "R@5": float(np.mean(rank_values <= 5) * 100.0),
        "R@10": float(np.mean(rank_values <= 10) * 100.0),
        "MRR": float(np.mean(1.0 / rank_values)),
    }
    value["Rsum"] = value["R@1"] + value["R@5"] + value["R@10"]
    return value


def alpha_grid() -> list[float]:
    return np.round(np.arange(0.0, 1.0001, 0.01), 2).tolist()


def select_alpha(validation_rows: list[dict]) -> tuple[float, list[dict]]:
    curve = []
    for alpha in alpha_grid():
        value = {"alpha": float(alpha), **metrics(ranks(validation_rows, float(alpha)))}
        curve.append(value)
    best = max(curve, key=lambda item: (item["Rsum"], item["MRR"], item["R@1"], -item["alpha"]))
    return float(best["alpha"]), curve


def mean_metric(rows: list[dict], field: str) -> dict[str, float]:
    return {metric: sum(float(row[field][metric]) for row in rows) / len(rows) for metric in METRICS}
