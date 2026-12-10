"""Full-gallery validation and scoring for the main ObjBridge method."""

from hashlib import sha256
from itertools import product, zip_longest
import json
from pathlib import Path

import numpy as np


DATASETS = ("scanrefer", "scenedepict", "sr3d", "nr3d")
METHODS = ("vsepp", "vse_infty", "chan", "esa", "rcl_sgraf", "crcl", "roma")
ENCODERS = ("bigru", "bert")
METRICS = ("R@1", "R@5", "R@10", "Rsum", "MRR")
SPLITS = ("val", "test")
VIEWS = ("full", "target")


def select_cells(dataset=None, method=None, encoder=None):
    return list(product(
        (dataset,) if dataset else DATASETS,
        (method,) if method else METHODS,
        (encoder,) if encoder else ENCODERS,
    ))


def query_identity(row):
    return (
        row["key"],
        row["scene_id"],
        sha256(row["description"].encode("utf-8")).hexdigest(),
    )


def _cache_rows(path, expected_hash):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for line in handle:
            if expected_hash is not None:
                digest.update(line)
            if line.strip():
                yield json.loads(line)
    if expected_hash is not None and digest.hexdigest() != expected_hash:
        raise ValueError(f"{path}: SHA-256 mismatch")


def _query_token(row):
    return query_identity({
        "key": row["key"],
        "scene_id": row["gt_scene_id"],
        "description": row["description"],
    })


def _check_candidates(row, gallery, path):
    candidates = row["candidates"]
    if len(candidates) != len(gallery) or {c["scene_id"] for c in candidates} != gallery:
        raise ValueError(f"{path}: incomplete or duplicate gallery for {row['key']}")
    if row["gt_scene_id"] not in gallery:
        raise ValueError(f"{path}: ground-truth scene absent from gallery")
    if any(c["coarse_rank"] != rank for rank, c in enumerate(candidates, 1)):
        raise ValueError(f"{path}: candidates must be ordered by contiguous native global rank")
    return candidates


def load_validated(context, target, gallery, queries=None, *, hashes=(None, None)):
    """Read aligned Context/Target scores, optionally binding independent queries and hashes."""
    expected_gallery = set(gallery)
    if not gallery or len(gallery) != len(expected_gallery):
        raise ValueError("gallery must be a nonempty list of unique scene IDs")
    left_rows = _cache_rows(context, hashes[0])
    right_rows = _cache_rows(target, hashes[1])
    missing = object()
    coarse, full, local, gt = [], [], [], []
    seen = set()
    for index, (left, right) in enumerate(
        zip_longest(left_rows, right_rows, fillvalue=missing)
    ):
        if left is missing or right is missing:
            raise ValueError(f"{context}: Full/Target query counts differ")
        key = left["key"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"{context}: duplicate or empty query key")
        seen.add(key)
        if (key, left["gt_scene_id"]) != (right["key"], right["gt_scene_id"]):
            raise ValueError(f"{context}: Full/Target query alignment differs")
        if queries is not None and (
            index >= len(queries)
            or _query_token(left) != queries[index]
            or _query_token(right) != queries[index]
        ):
            raise ValueError(f"{context}: canonical query identity differs at row {index + 1}")

        candidates = _check_candidates(left, expected_gallery, context)
        target_candidates = right["candidates"]
        if len(candidates) != len(target_candidates):
            raise ValueError(f"{context}: Full/Target candidate counts differ")
        for a, b in zip(candidates, target_candidates):
            if (a["scene_id"], a["coarse_rank"], a["coarse_score"]) != (
                b["scene_id"], b["coarse_rank"], b["coarse_score"]
            ):
                raise ValueError(f"{context}: Full/Target candidate alignment differs")
        gt.append(next(i for i, c in enumerate(candidates) if c["scene_id"] == left["gt_scene_id"]))
        coarse.append([c["coarse_score"] for c in candidates])
        full.append([c["target_score"] for c in candidates])
        local.append([c["target_score"] for c in target_candidates])

    if not coarse or (queries is not None and len(seen) != len(queries)):
        raise ValueError(f"{context}: empty cache or canonical query count differs")
    with np.errstate(over="ignore", invalid="ignore"):
        scores = tuple(np.asarray(view, dtype=np.float32) for view in (coarse, full, local))
    if not all(np.isfinite(view).all() for view in scores):
        raise ValueError(f"{context}: non-finite score")
    return *scores, np.asarray(gt, dtype=np.int32)


def rank(scores, gt):
    gt_scores = scores[np.arange(len(gt)), gt][:, None]
    earlier = np.arange(scores.shape[1])[None, :] < gt[:, None]
    return 1 + (scores > gt_scores).sum(axis=1) + ((scores == gt_scores) & earlier).sum(axis=1)


def metrics(ranks):
    result = {f"R@{k}": float((ranks <= k).mean() * 100.0) for k in (1, 5, 10)}
    result["Rsum"] = sum(result.values())
    result["MRR"] = float((1.0 / ranks).mean())
    return result


def _raw_inputs(split, beta, rule):
    if rule != "raw" or beta != 0.5:
        raise ValueError("the main method uses raw fusion and beta=0.5")
    coarse, full, target, gt = split
    # The original scalar evaluator added the views in float32 and applied the
    # Python-float weights in float64. Make that promotion explicit on NumPy 2.
    object_score = 0.5 * (full.astype(np.float32) + target.astype(np.float32)).astype(np.float64)
    return coarse.astype(np.float32).astype(np.float64), object_score, gt


def _ranks(inputs, alpha):
    coarse, object_score, gt = inputs
    return rank((1.0 - alpha) * coarse + alpha * object_score, gt)


def evaluate_ranks(split, alpha, beta=0.5, rule="raw"):
    return _ranks(_raw_inputs(split, beta, rule), alpha)


def evaluate(split, alpha, beta=0.5, rule="raw"):
    return metrics(evaluate_ranks(split, alpha, beta, rule))


def select_alpha(split, beta=0.5, rule="raw"):
    inputs = _raw_inputs(split, beta, rule)
    best_key = None
    for step in range(101):
        alpha = step / 100
        value = metrics(_ranks(inputs, alpha))
        key = value["Rsum"], value["MRR"], value["R@1"], -alpha
        if best_key is None or key > best_key:
            best_key, best_alpha, best_metrics = key, alpha, value
    return best_alpha, best_metrics
