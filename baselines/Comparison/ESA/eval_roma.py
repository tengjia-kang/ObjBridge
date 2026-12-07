#!/usr/bin/env python3
"""Evaluate an ESA checkpoint with the RoMa text-to-scene protocol."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import BertTokenizer


ROOT = Path(__file__).resolve().parent


def evaluate(
    model_path: str,
    data_root: str,
    text_enc_type: str,
    output_json: str | None = None,
) -> dict:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    opt = checkpoint["opt"]
    opt.data_path = data_root
    opt.data_root = data_root
    opt.workers = int(getattr(opt, "workers", 4))
    opt.text_enc_type = text_enc_type

    variant_root = ROOT / ("ESA_BIGRU" if opt.text_enc_type == "bigru" else "ESA_BERT")
    sys.path.insert(0, str(variant_root))

    from lib.datasets import image_caption
    from lib.evaluation import compute_sim, encode_data
    from lib.vse import VSEModel
    from roma_evaluation import text_to_scene_metrics

    if opt.text_enc_type == "bigru":
        from lib.vocab import deserialize_vocab

        vocab_name = "nr3d_vocab.json" if opt.data_name == "nr3d" else "my_data_vocab.json"
        vocab = deserialize_vocab(os.path.join(opt.vocab_path, vocab_name))
        vocab.add_word("<mask>")
        opt.vocab_size = len(vocab)
    else:
        tokenizer = BertTokenizer.from_pretrained(opt.bert_path, local_files_only=True)
        vocab = tokenizer
        opt.vocab_size = len(tokenizer.vocab)

    loader = image_caption.get_test_loader("dev", opt.data_name, vocab, opt.batch_size, opt.workers, opt)
    model = VSEModel(opt)
    if opt.text_enc_type == "bert" and not model.is_data_parallel:
        model.make_data_parallel()
    model.load_state_dict(checkpoint["model"])
    model.val_start()

    with torch.no_grad():
        kwargs = {"backbone": True} if getattr(opt, "precomp_enc_type", "basic") == "backbone" else {}
        image_embs, caption_embs = encode_data(model, loader, log_step=10**9, logging=lambda _: None, **kwargs)

    scene_indices = loader.dataset.scene_indices
    scene_rows = [scene_indices.index(scene) for scene in dict.fromkeys(scene_indices)]
    metrics = text_to_scene_metrics(compute_sim(image_embs[scene_rows], caption_embs).T, scene_indices)
    result = {
        "dataset": opt.data_name,
        "text_encoder": opt.text_enc_type,
        "checkpoint": str(Path(model_path).resolve()),
        "queries": len(loader.dataset),
        "scenes": len(loader.dataset.feature_scene_ids),
        "metrics": metrics,
    }
    if output_json:
        target = Path(output_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--text_enc_type", required=True, choices=("bigru", "bert"))
    parser.add_argument("--output_json")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model_path, args.data_root, args.text_enc_type, args.output_json), indent=2))


if __name__ == "__main__":
    main()
