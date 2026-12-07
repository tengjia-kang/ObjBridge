#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import BertTokenizer

from lib.datasets import image_caption
from lib.evaluation import LogCollector, compute_sim, encode_data
from lib.vse import VSEModel
from lib.vocab import deserialize_vocab
from roma_config import require_bert_path, vocab_filename
from roma_evaluation import text_to_scene_metrics
from roma_runs import format_markdown_metrics


def evaluate(model_path: str, data_root: str, output_json: str | None = None) -> dict:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    opt = checkpoint["opt"]
    opt.data_root = data_root
    opt.data_path = data_root
    opt.workers = int(getattr(opt, "workers", 4))
    # Legacy checkpoints may omit optimizer-only BERT metadata even though the
    # model constructor creates optimizer groups during evaluation.
    opt.bert_learning_rate = float(getattr(opt, "bert_learning_rate", 3e-5))
    opt.bert_warmup_steps = int(getattr(opt, "bert_warmup_steps", 0))
    if opt.text_enc_type == "bert":
        opt.bert_path = str(require_bert_path(opt.bert_path))
        vocab = BertTokenizer.from_pretrained(opt.bert_path, local_files_only=True)
        opt.vocab_size = len(vocab.vocab)
    else:
        vocab = deserialize_vocab(os.path.join(opt.vocab_path, vocab_filename(opt.data_name)))
        opt.vocab_size = len(vocab)
    loader = image_caption.get_test_loader("val", opt.data_name, vocab, opt.batch_size, opt.workers, opt)
    model = VSEModel(opt)
    model.load_state_dict(checkpoint["model"])
    model.val_start()
    model.logger = LogCollector()
    with torch.no_grad():
        image_embs, caption_embs = encode_data(model, loader, log_step=10**9, logging=lambda _: None)
    scene_rows = [loader.dataset.scene_indices.index(scene) for scene in dict.fromkeys(loader.dataset.scene_indices)]
    metrics = text_to_scene_metrics(compute_sim(image_embs[scene_rows], caption_embs).T, loader.dataset.scene_indices)
    result = {"dataset": opt.data_name, "text_encoder": opt.text_enc_type, "checkpoint": str(Path(model_path).resolve()), "queries": len(loader.dataset), "scenes": len(loader.dataset.feature_scene_ids), "metrics": metrics}
    if output_json:
        target = Path(output_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2), encoding="utf-8")
        target.with_suffix(".md").write_text(format_markdown_metrics(opt.data_name, opt.text_enc_type, metrics), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_json")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model_path, args.data_root, args.output_json), indent=2))
