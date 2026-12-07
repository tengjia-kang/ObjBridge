"""Strict full-gallery interface around the frozen float32 paper evaluator."""
from pathlib import Path
import json
import numpy as np
from retrieval.evaluate_r3bridge_all_candidate_analyses import (
    DATASETS, METHODS, ENCODERS, METRICS, load_split, evaluate, select_alpha,
)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def validate_cache(path, gallery):
    gallery = list(gallery)
    if not gallery or len(gallery) != len(set(gallery)):
        raise ValueError('gallery must be a nonempty list of unique scene IDs')
    seen = set()
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f'empty cache: {path}')
    for row in rows:
        if not row['key'] or row['key'] in seen:
            raise ValueError(f'duplicate or empty query key in {path}')
        seen.add(row['key'])
        candidates = row['candidates']
        ids = [c['scene_id'] for c in candidates]
        if len(ids) != len(gallery) or set(ids) != set(gallery):
            raise ValueError(f'incomplete or duplicate gallery in {path}: {row["key"]}')
        if row['gt_scene_id'] not in gallery:
            raise ValueError('ground-truth scene absent from gallery')
        if [c['coarse_rank'] for c in candidates] != list(range(1, len(gallery)+1)):
            raise ValueError('candidates must be ordered by contiguous native global rank')
        if not np.isfinite([[c['coarse_score'], c['target_score']] for c in candidates]).all():
            raise ValueError('non-finite score')
    return seen


def load_validated(context, target, gallery):
    validate_cache(context, gallery)
    validate_cache(target, gallery)
    return load_split(Path(context), Path(target))
