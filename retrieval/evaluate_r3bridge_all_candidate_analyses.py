#!/usr/bin/env python3
"""Run paper analyses on the raw full-split-candidate R3Bridge matrix."""
from __future__ import annotations

import json
from itertools import zip_longest
from pathlib import Path

import numpy as np


DATASETS = ("scanrefer", "scenedepict", "sr3d", "nr3d")
METHODS = ("vsepp", "vse_infty", "chan", "esa", "rcl_sgraf", "crcl", "roma")
ENCODERS = ("bigru", "bert")
METRICS = ("R@1", "R@5", "R@10", "Rsum", "MRR")
def jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_split(full_path: Path, target_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coarse, full, target, gt = [], [], [], []
    full_rows, target_rows = jsonl(full_path), jsonl(target_path)
    count = 0
    sentinel = object()
    for left, right in zip_longest(full_rows, target_rows, fillvalue=sentinel):
        if left is sentinel or right is sentinel:
            raise ValueError(f"{full_path}: Full/Target cache row counts differ")
        count += 1
        if (left["key"], left["gt_scene_id"]) != (right["key"], right["gt_scene_id"]):
            raise ValueError(f"{full_path}: Full/Target query alignment differs")
        lc, rc = left["candidates"], right["candidates"]
        if len(lc) != len(rc):
            raise ValueError(f"{full_path}: Full/Target candidate counts differ")
        for a, b in zip(lc, rc):
            if (a["scene_id"], a["coarse_rank"], a["coarse_score"]) != (
                b["scene_id"], b["coarse_rank"], b["coarse_score"]
            ):
                raise ValueError(f"{full_path}: Full/Target candidate alignment differs")
        gt.append(next(i for i, item in enumerate(lc) if item["scene_id"] == left["gt_scene_id"]))
        coarse.append([float(item["coarse_score"]) for item in lc])
        full.append([float(item["target_score"]) for item in lc])
        target.append([float(item["target_score"]) for item in rc])
    if not count:
        raise ValueError(f"{full_path}: empty cache")
    return (
        np.asarray(coarse, dtype=np.float32),
        np.asarray(full, dtype=np.float32),
        np.asarray(target, dtype=np.float32),
        np.asarray(gt, dtype=np.int32),
    )


def load_cell(root: Path, dataset: str, method: str, encoder: str) -> dict:
    base = root / "caches" / dataset / method / encoder
    return {
        "dataset": dataset,
        "method": method,
        "encoder": encoder,
        "val": load_split(base / "val_full.jsonl", base / "val_target.jsonl"),
        "test": load_split(base / "test_full.jsonl", base / "test_target.jsonl"),
    }


def normalize(values: np.ndarray, rule: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if rule == "raw":
        return values
    if rule == "minmax":
        lo, hi = values.min(axis=1, keepdims=True), values.max(axis=1, keepdims=True)
        return np.divide(values - lo, hi - lo, out=np.zeros_like(values), where=hi > lo)
    if rule == "zscore":
        mean, std = values.mean(axis=1, keepdims=True), values.std(axis=1, keepdims=True)
        return np.divide(values - mean, std, out=np.zeros_like(values), where=std > 1e-12)
    if rule == "rank":
        order = np.argsort(-values, axis=1, kind="stable")
        ranks = np.empty_like(order)
        ranks[np.arange(len(values))[:, None], order] = np.arange(values.shape[1])[None, :]
        return 1.0 - ranks / max(values.shape[1] - 1, 1)
    raise ValueError(rule)


def rank(scores: np.ndarray, gt: np.ndarray) -> np.ndarray:
    gt_scores = scores[np.arange(len(gt)), gt]
    higher = (scores > gt_scores[:, None]).sum(axis=1)
    earlier = (
        (scores == gt_scores[:, None])
        & (np.arange(scores.shape[1])[None, :] < gt[:, None])
    ).sum(axis=1)
    return 1 + higher + earlier


def metrics(ranks: np.ndarray) -> dict[str, float]:
    result = {f"R@{k}": float((ranks <= k).mean() * 100.0) for k in (1, 5, 10)}
    result["Rsum"] = sum(result[f"R@{k}"] for k in (1, 5, 10))
    result["MRR"] = float((1.0 / ranks).mean())
    return result


def evaluate(split: tuple[np.ndarray, ...], alpha: float, beta: float, rule: str) -> dict[str, float]:
    return metrics(evaluate_ranks(split, alpha, beta, rule))


def evaluate_ranks(
    split: tuple[np.ndarray, ...], alpha: float, beta: float, rule: str
) -> np.ndarray:
    coarse, full, target, gt = split
    c, f, t = (normalize(values, rule) for values in (coarse, full, target))
    scores = (1.0 - alpha) * c + alpha * ((1.0 - beta) * f + beta * t)
    return rank(scores, gt)


def select_alpha(split: tuple[np.ndarray, ...], beta: float, rule: str) -> tuple[float, dict[str, float]]:
    best = None
    for alpha in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        value = evaluate(split, float(alpha), beta, rule)
        key = (value["Rsum"], value["MRR"], value["R@1"], -float(alpha))
        if best is None or key > best[0]:
            best = (key, float(alpha), value)
    assert best is not None
    return best[1], best[2]


