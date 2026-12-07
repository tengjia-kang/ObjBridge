#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
CHAN_ROOT = REPO_ROOT / "baselines" / "Comparison" / "CHAN"
sys.path.insert(0, str(CHAN_ROOT))

from eval_roma import build_loader  # noqa: E402
from lib.evaluation import compute_sims, encode_data  # noqa: E402
from lib.model import Model  # noqa: E402
from train import _encode_scene_features  # noqa: E402


def _read_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _scene_metrics(scores: np.ndarray, target_indices: List[int]) -> Dict[str, float]:
    ranks = []
    for row, target in zip(scores, target_indices):
        order = np.argsort(-row, kind="stable")
        ranks.append(int(np.where(order == target)[0][0]) + 1)
    return {
        "queries": len(ranks),
        **{f"R@{k}": 100.0 * sum(rank <= k for rank in ranks) / max(len(ranks), 1) for k in (1, 5, 10, 30, 50)},
        "MRR": sum(1.0 / rank for rank in ranks) / max(len(ranks), 1),
    }


def _caption_key(scene_id: object, description: object) -> tuple[str, str]:
    normalized = re.sub(r"\s+", " ", str(description or "").strip().lower())
    return str(scene_id or ""), normalized


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CHAN scene-level T2I candidates in HOAR coarse JSONL format.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab-path", required=True)
    parser.add_argument("--data-root", default="RoMa/data")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--bert-path", default="", help="Override a stale BERT path stored in the checkpoint.")
    parser.add_argument("--query-jsonl", required=True, help="Current HOAR query index with query_uid/raw_key.")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--metadata-json", required=True)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    opt = checkpoint["opt"]
    if getattr(opt, 'data_name', '') == 'nr3d' and args.split == 'test':
        from repair_nr3d_test_protocol import assert_valid_nr3d_test
        assert_valid_nr3d_test(args.data_root)
    opt.data_path = args.data_root
    opt.data_root = args.data_root
    opt.vocab_path = args.vocab_path
    opt.workers = int(args.workers)
    if args.bert_path:
        opt.bert_path = args.bert_path
    loader = build_loader(opt, args.split)
    model = Model(opt)
    model.load_state_dict(checkpoint["model"])
    model.val_start()
    with torch.no_grad():
        _, cap_embs, _, cap_lens, scene_indices = encode_data(model, loader, return_scene_indices=True)
        image_embs, image_lens = _encode_scene_features(model, loader.dataset.images, opt.batch_size)
        # RoMa scenes contain up to 200 regions. A 128x128 CHAN shard can
        # exceed 24 GB, while a smaller shard produces the same scores.
        similarities = compute_sims(
            image_embs, cap_embs, image_lens, cap_lens, model, shard_size=32
        ).T

    query_rows = _read_jsonl(Path(args.query_jsonl))
    if len(query_rows) != similarities.shape[0]:
        raise ValueError(f"query count mismatch: HOAR index={len(query_rows)} CHAN={similarities.shape[0]}")
    caption_rows = defaultdict(deque)
    canonical_caption_index = {}
    for index, (scene_id, caption) in enumerate(zip(loader.dataset.scene_ids, loader.dataset.captions)):
        key = _caption_key(scene_id, caption)
        caption_rows[key].append(index)
        canonical_caption_index.setdefault(key, index)
    query_to_caption = []
    reused_captions = 0
    for query in query_rows:
        key = _caption_key(query.get("scene_id"), query.get("description"))
        if caption_rows[key]:
            query_to_caption.append(caption_rows[key].popleft())
        elif key in canonical_caption_index:
            query_to_caption.append(canonical_caption_index[key])
            reused_captions += 1
        else:
            raise ValueError(f"HOAR query is absent from CHAN captions: {key}")

    feature_scene_ids = list(loader.dataset.feature_scene_ids)
    if similarities.shape[1] != len(feature_scene_ids):
        raise ValueError("CHAN similarity scene dimension does not match feature_scene_ids")
    scene_to_index = {scene_id: index for index, scene_id in enumerate(feature_scene_ids)}
    output = []
    for index, query in enumerate(query_rows):
        ordered = np.argsort(-similarities[query_to_caption[index]], kind="stable")[: int(args.top_k)]
        output.append({
            "direction": "t2i",
            "key": query["key"],
            "query_uid": query.get("query_uid", query["key"]),
            "raw_key": query.get("raw_key"),
            "scene_id": query["scene_id"],
            "description": query.get("description", ""),
            "source": f"chan_{opt.text_enc_type}_scene_level",
            "dataset": str(opt.data_name),
            "text_encoder": str(opt.text_enc_type),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "candidates": [
                {"scene_id": feature_scene_ids[int(scene_index)], "score": float(similarities[query_to_caption[index], scene_index])}
                for scene_index in ordered
            ],
        })
    _write_jsonl(Path(args.output_jsonl), output)
    targets = [scene_to_index[str(query["scene_id"])] for query in query_rows]
    aligned_scores = np.asarray([similarities[index] for index in query_to_caption], dtype=np.float32)
    metadata = {
        "method": "CHAN",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "queries": len(output),
        "scenes": len(feature_scene_ids),
        "top_k": int(args.top_k),
        "metrics": _scene_metrics(aligned_scores, targets),
        "reused_caption_rows": reused_captions,
        "output_jsonl": str(Path(args.output_jsonl).resolve()),
    }
    Path(args.metadata_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metadata_json).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
