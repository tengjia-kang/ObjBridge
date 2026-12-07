#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import tensorboard_logger as tb_logger
import torch
from transformers import BertTokenizer

import data
from checkpointing import build_checkpoint, restore_checkpoint
from evaluation import AverageMeter, LogCollector, encode_data
from manifest import build_run_manifest
from model import VSE
from roma import canonical_dataset_name, is_roma_dataset, source_paths
from roma_config import require_bert_path, vocab_filename
from roma_evaluation import DEFAULT_KS, text_to_scene_metrics
from vocab import deserialize_vocab


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train VSE++ on RoMa text-to-3D retrieval data.")
    parser.add_argument("--data_name", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--data_path", default="")
    parser.add_argument("--vocab_path", required=True)
    parser.add_argument("--text_enc_type", choices=["bigru", "bert"], required=True)
    parser.add_argument("--bert_path", default="")
    parser.add_argument("--num_epochs", type=int, required=True)
    parser.add_argument("--early_stop_patience", type=int, default=10,
                        help="Stop after this many consecutive validation epochs without R@1 improvement; 0 disables early stopping.")
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--lr_update", type=int, required=True)
    parser.add_argument("--logger_name", required=True)
    parser.add_argument("--img_dim", type=int, default=1024)
    parser.add_argument("--embed_size", type=int, default=1024)
    parser.add_argument("--word_dim", type=int, default=300)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--grad_clip", type=float, default=2.0)
    parser.add_argument("--bert_grad_clip", type=float, default=1.0)
    parser.add_argument("--bert_learning_rate", type=float, default=3e-5)
    parser.add_argument("--bert_weight_decay", type=float, default=0.01)
    parser.add_argument("--bert_warmup_steps", type=int, default=0,
                        help="Linear BERT warmup steps; 0 selects 10%% of total training steps.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log_step", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--resume", default="")
    parser.add_argument("--resume_lr_scale", type=float, default=1.0,
                        help="Multiply every restored optimizer group's initial/current learning rate.")
    parser.add_argument("--reset_best_on_resume", action="store_true",
                        help="Select model_best only from epochs run after resuming.")
    parser.add_argument("--weights_only", action="store_true")
    parser.add_argument("--max_violation", action="store_true")
    parser.add_argument("--measure", default="cosine", choices=["cosine", "order"])
    parser.add_argument("--use_abs", action="store_true")
    parser.add_argument("--no_imgnorm", action="store_true")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--cnn_type", default="vgg19")
    parser.add_argument("--crop_size", type=int, default=224)
    parser.add_argument("--use_restval", action="store_true")
    parser.add_argument("--reset_train", action="store_true")
    return parser


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_vocab(opt):
    if opt.text_enc_type == "bert":
        opt.bert_path = str(require_bert_path(opt.bert_path))
        tokenizer = BertTokenizer.from_pretrained(opt.bert_path, local_files_only=True)
        opt.vocab_size = len(tokenizer.vocab)
        return tokenizer
    vocab = deserialize_vocab(os.path.join(opt.vocab_path, vocab_filename(opt.data_name)))
    opt.vocab_size = len(vocab)
    return vocab


def encode_scene_features(model: VSE, features: np.ndarray, batch_size: int) -> np.ndarray:
    device = next(model.img_enc.parameters()).device
    encoded = []
    for start in range(0, len(features), batch_size):
        batch = torch.as_tensor(features[start:start + batch_size], dtype=torch.float32, device=device)
        encoded.append(model.img_enc(batch).detach().cpu().numpy())
    return np.concatenate(encoded, axis=0)


def validate_roma(opt, loader, model: VSE, *, record_metrics: bool = True) -> dict:
    model.val_start()
    with torch.no_grad():
        _, caption_embs = encode_data(model, loader, opt.log_step, lambda _: None)
        scene_embs = encode_scene_features(model, loader.dataset.images, opt.batch_size)
    metrics = text_to_scene_metrics(caption_embs.dot(scene_embs.T), loader.dataset.scene_indices, ks=DEFAULT_KS)
    if record_metrics:
        for key in ["R@1", "R@5", "R@10", "R@30", "MedR", "MeanR", "MRR", "Rsum"]:
            tb_logger.log_value(key.replace("@", ""), metrics[key], step=model.Eiters)
    logging.info("Text to scene: %s", metrics)
    return metrics


def train_epoch(opt, loader, model: VSE, epoch: int) -> None:
    if hasattr(loader.batch_sampler, "set_epoch"):
        loader.batch_sampler.set_epoch(epoch)
    batch_time, data_time, logger = AverageMeter(), AverageMeter(), LogCollector()
    model.train_start()
    end = time.time()
    for index, train_data in enumerate(loader):
        images, captions, lengths, text_ids = train_data
        scene_indices = [loader.dataset.scene_indices[item] for item in text_ids]
        if len(scene_indices) != len(set(scene_indices)):
            raise RuntimeError("scene-unique sampler emitted duplicate scenes")
        data_time.update(time.time() - end)
        if opt.text_enc_type == "bert":
            total_steps = max(1, int(opt.total_training_steps))
            step = min(model.Eiters, total_steps - 1)
            cosine = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            for group in model.optimizer.param_groups:
                base_lr = float(group["initial_lr"])
                warmup = 1.0
                if str(group.get("group_name", "")).startswith("bert"):
                    warmup = min(1.0, float(step + 1) / max(1, int(opt.bert_warmup_steps)))
                group["lr"] = base_lr * cosine * warmup
        model.logger = logger
        model.train_emb(images, captions, lengths, text_ids)
        batch_time.update(time.time() - end)
        end = time.time()
        if model.Eiters % opt.log_step == 0:
            logging.info("Epoch [%s][%s/%s] %s", epoch, index, len(loader), logger)
        tb_logger.log_value("epoch", epoch, step=model.Eiters)
        tb_logger.log_value("batch_time", batch_time.val, step=model.Eiters)
        tb_logger.log_value("data_time", data_time.val, step=model.Eiters)
        logger.tb_log(tb_logger, step=model.Eiters)


def main() -> None:
    opt = build_parser().parse_args()
    opt.data_name = canonical_dataset_name(opt.data_name)
    if not is_roma_dataset(opt.data_name):
        raise ValueError("train_roma.py only supports RoMa datasets")
    if opt.img_dim != 1024:
        raise ValueError("RoMa VSE++ requires 1024-dimensional pooled DGCNN descriptors")
    set_seeds(opt.seed)
    run_dir = Path(opt.logger_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    tb_logger.configure(str(run_dir / "log"), flush_secs=5)
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    vocab = load_vocab(opt)
    train_loader = data.get_precomp_loader(opt.data_root, "train", vocab, opt, opt.batch_size, True, opt.workers)
    val_loader = data.get_precomp_loader(opt.data_root, "val", vocab, opt, opt.batch_size, False, opt.workers)
    manifest = build_run_manifest(source_paths(opt.data_root, opt.data_name, "train") + source_paths(opt.data_root, opt.data_name, "val"), repo_root=Path(__file__).parent)
    (run_dir / "input_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    model = VSE(opt)
    opt.total_training_steps = max(1, opt.num_epochs * len(train_loader))
    if opt.text_enc_type == "bert" and opt.bert_warmup_steps <= 0:
        opt.bert_warmup_steps = max(1, round(opt.total_training_steps * 0.1))
    start_epoch, best_score, best_metrics = 0, 0.0, {}
    if opt.resume:
        if opt.resume_lr_scale <= 0:
            raise ValueError("--resume_lr_scale must be positive")
        checkpoint = torch.load(opt.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        state = restore_checkpoint(checkpoint, model.optimizer, weights_only=opt.weights_only)
        start_epoch, best_metrics, model.Eiters = state.epoch, state.best_metrics, state.iterations
        best_score = best_metrics.get("R@1", 0.0)
        if opt.resume_lr_scale != 1.0:
            for group in model.optimizer.param_groups:
                group["initial_lr"] = float(group.get("initial_lr", group["lr"])) * opt.resume_lr_scale
                group["lr"] = float(group["lr"]) * opt.resume_lr_scale
            logging.info("Scaled restored optimizer learning rates by %.6g: %s", opt.resume_lr_scale,
                         [group["lr"] for group in model.optimizer.param_groups])
        if opt.reset_best_on_resume:
            best_score, best_metrics = float("-inf"), {}
            logging.info("Reset best-checkpoint selection for the resumed training phase.")
    stale_epochs = 0
    for epoch in range(start_epoch, opt.num_epochs):
        if opt.text_enc_type != "bert":
            for group in model.optimizer.param_groups:
                group["lr"] = opt.learning_rate * (0.1 ** (epoch // opt.lr_update))
        train_epoch(opt, train_loader, model, epoch)
        metrics = validate_roma(opt, val_loader, model)
        score = metrics["R@1"]
        is_best = score > best_score
        if is_best:
            best_score, best_metrics = score, metrics
            stale_epochs = 0
        else:
            stale_epochs += 1
        checkpoint = build_checkpoint(epoch=epoch + 1, model_state=model.state_dict(), optimizer=model.optimizer, best_score=best_score, best_metrics=best_metrics, iterations=model.Eiters, config=vars(opt), input_manifest=manifest)
        checkpoint["opt"] = opt
        checkpoint["selection_metric"] = "R@1"
        torch.save(checkpoint, run_dir / "checkpoint.pth.tar")
        if is_best:
            torch.save(checkpoint, run_dir / "model_best.pth.tar")
        if opt.early_stop_patience > 0 and stale_epochs >= opt.early_stop_patience:
            logging.info("Early stopping at epoch %d: validation R@1 did not improve for %d epochs.", epoch + 1, opt.early_stop_patience)
            break
    logging.info("Best RoMa metrics: %s", best_metrics)


if __name__ == "__main__":
    main()
