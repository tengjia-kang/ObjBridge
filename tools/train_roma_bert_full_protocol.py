#!/usr/bin/env python3
"""Train/evaluate RoMa BERT under scene-ID based protocols.

Unlike ``RoMa/BERT/train.py``, this adapter does not assume a fixed number of
captions per scene.  The network (``VSEModel``), point-token inputs, vocabulary,
and CCL loss remain those of the original RoMa implementation.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
ROMA_BIGRU = ROOT / "baselines" / "RoMa" / "BERT"
sys.path.insert(0, str(ROMA_BIGRU))
sys.path.insert(0, str(ROOT))

from lib.datasets.image_caption import process_caption  # type: ignore  # noqa: E402
from transformers import BertTokenizer
from lib.vse import VSEModel  # type: ignore  # noqa: E402
from tools.roma_comparison_protocol import SceneUniqueBatchSampler, load_roma_bundle, text_to_scene_metrics  # noqa: E402


def _positions_for_bundle(data_root: str, dataset: str, split: str, feature_scene_ids: Sequence[str]) -> np.ndarray:
    """Load positional caches with exactly the same scene-ID mapping as features."""
    root = Path(data_root)
    if dataset == "nr3d":
        mapping = {}
        pool_splits = ("test",) if split == "test" else ("train", "val")
        for source, prefix in (("scanrefer", "pt2vec_200_random_pos"), ("scenedepict", "3D_Text_Retrv_pos")):
            for source_split in pool_splits:
                source_bundle = load_roma_bundle(data_root, source, source_split)
                positions = np.load(root / f"{prefix}_{source_split}.npy")
                mapping.update({scene_id: positions[index] for index, scene_id in enumerate(source_bundle.feature_scene_ids) if scene_id not in mapping})
        missing = [scene_id for scene_id in feature_scene_ids if scene_id not in mapping]
        if missing:
            raise ValueError(f"Nr3D scenes missing position cache: {missing[:5]}")
        return np.stack([mapping[scene_id] for scene_id in feature_scene_ids]).astype(np.float32)
    prefix = {"scanrefer": "pt2vec_200_random_pos", "scenedepict": "3D_Text_Retrv_pos", "3dllm": "3d_llm_pos"}[dataset]
    return np.load(root / f"{prefix}_{split}.npy").astype(np.float32)


class RoMaSceneCaptionDataset(Dataset):
    def __init__(self, bundle, positions, tokenizer):
        self.bundle, self.tokenizer = bundle, tokenizer
        self.pos = np.asarray(positions, dtype=np.float32)
        if self.pos.shape[:2] != self.bundle.features.shape[:2] or self.pos.shape[-1] != 3:
            raise ValueError(f"position/feature shape mismatch: {self.pos.shape} vs {self.bundle.features.shape}")

    def __len__(self):
        return len(self.bundle.captions)

    def __getitem__(self, index):
        scene_index = self.bundle.scene_indices[index]
        caption = process_caption(self.tokenizer, self.tokenizer.basic_tokenizer.tokenize(self.bundle.captions[index]), False).long()
        return (
            torch.from_numpy(np.asarray(self.bundle.features[scene_index], dtype=np.float32)),
            torch.from_numpy(self.pos[scene_index]),
            caption,
            int(scene_index),
            int(index),
        )


def _collate(batch):
    points, positions, captions, scene_indices, caption_indices = zip(*batch)
    max_len = max(len(caption) for caption in captions)
    # RoMa/BERT's text encoder builds its pooling mask at a fixed length 500.
    targets = torch.zeros(len(batch), 1, 500, dtype=torch.long)
    lengths = torch.zeros(len(batch), 1, dtype=torch.long)
    for row, caption in enumerate(captions):
        targets[row, 0, :len(caption)] = caption
        lengths[row, 0] = len(caption)
    return torch.stack(points), torch.tensor([point.shape[0] for point in points]), targets, lengths, list(scene_indices), torch.stack(positions), list(caption_indices)


def _options(args, vocab_size: int):
    return SimpleNamespace(
        grad_clip=args.grad_clip, img_dim=1024, embed_size=args.embed_size,
        no_imgnorm=False, no_txtnorm=False, word_dim=args.word_dim, vocab_size=vocab_size,
        num_layers=args.num_layers, learning_rate=args.learning_rate, optim="adam", hardnum=2, bert_path=args.bert_path, precomp_enc_type="basic", backbone_source="detector", backbone_path="",
        data_name=args.dataset, data_root=args.roma_data_root, full_protocol=True,
    )


def _encode(model: VSEModel, loader: DataLoader, device: torch.device):
    model.val_start()
    scenes, captions, caption_scene_indices = [], [], []
    seen_scenes = set()
    with torch.no_grad():
        for points, point_lengths, text, text_lengths, scene_indices, positions, _ in loader:
            points, point_lengths, text, positions = points.to(device), point_lengths.to(device), text.to(device), positions.to(device)
            image_1, image_2, text_1, text_2 = model.forward_emb(points, text.reshape(text.shape[0], text.shape[2]), text_lengths.reshape(-1).tolist(), image_lengths=point_lengths, pos=positions)
            for row, scene_index in enumerate(scene_indices):
                if scene_index not in seen_scenes:
                    scenes.append(image_2[row].detach().cpu().numpy())
                    seen_scenes.add(scene_index)
            captions.extend(text_2.detach().cpu().numpy())
            caption_scene_indices.extend(scene_indices)
    return np.asarray(scenes, dtype=np.float32), np.asarray(captions, dtype=np.float32), caption_scene_indices


def _evaluate(model, loader, device):
    images, texts, target_indices = _encode(model, loader, device)
    sims = images @ texts.T
    return text_to_scene_metrics(sims, target_indices), sims


def _save(path: Path, epoch: int, model, opt, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt, "metrics": metrics, "full_protocol": True}, path)


def main():
    parser = argparse.ArgumentParser(description="RoMa BiGRU full scene-ID protocol trainer.")
    parser.add_argument("--dataset", choices=["nr3d", "scanrefer", "scenedepict", "3dllm"], required=True)
    parser.add_argument("--roma-data-root", default=str(ROOT / "baselines" / "RoMa" / "data"))
    parser.add_argument("--vocab-path", default=None, help="Defaults to nr3d_vocab.json for Nr3D and my_data_vocab.json otherwise.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--early-stop-patience", type=int, default=10,
                        help="Stop after this many consecutive validation epochs without Rsum improvement; 0 disables early stopping.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--lr-update", type=int, default=15)
    parser.add_argument("--word-dim", type=int, default=300)
    parser.add_argument("--embed-size", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--bert-path", required=True)
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-split", choices=["val", "test"], default="val")
    parser.add_argument("--coarse-split", choices=["val", "test"], default=None,
                        help="Split used for --coarse-jsonl; defaults to --eval-split.")
    parser.add_argument("--coarse-jsonl", default=None)
    parser.add_argument("--metrics-json", default=None, help="Optional path for metrics of --eval-split.")
    parser.add_argument("--query-key-prefix", default=None,
                        help="Stable query key prefix; defaults to the structured-index dataset name.")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--log-step", type=int, default=100, help="Print a progress line every N training batches.")
    parser.add_argument("--max-train-batches", type=int, default=0, help="Optional per-epoch cap for smoke tests.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip validation; useful for a training-step smoke test.")
    args = parser.parse_args()
    if args.dataset == 'nr3d' and 'test' in (args.eval_split, args.coarse_split):
        from repair_nr3d_test_protocol import assert_valid_nr3d_test
        assert_valid_nr3d_test(args.roma_data_root)
    if args.batch_size != 8:
        raise ValueError("RoMa/BERT CCL loss is implemented with a fixed batch size of 8")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.vocab_path is None:
        args.vocab_path = str(ROOT / "baselines" / "RoMa" / "vocab" / ("nr3d_vocab.json" if args.dataset == "nr3d" else "my_data_vocab.json"))
    tokenizer = BertTokenizer.from_pretrained(args.bert_path, local_files_only=True)
    opt = _options(args, len(tokenizer.vocab))
    train_bundle = load_roma_bundle(args.roma_data_root, args.dataset, "train")
    eval_split = args.eval_split
    coarse_split = args.coarse_split or eval_split
    val_bundle = load_roma_bundle(args.roma_data_root, args.dataset, eval_split)
    train_pos = _positions_for_bundle(args.roma_data_root, args.dataset, "train", train_bundle.feature_scene_ids)
    val_pos = _positions_for_bundle(args.roma_data_root, args.dataset, eval_split, val_bundle.feature_scene_ids)
    train_dataset, val_dataset = RoMaSceneCaptionDataset(train_bundle, train_pos, tokenizer), RoMaSceneCaptionDataset(val_bundle, val_pos, tokenizer)
    sampler = SceneUniqueBatchSampler(train_bundle.scene_indices, args.batch_size, shuffle=True, seed=args.seed)
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=args.workers, pin_memory=True, collate_fn=_collate)
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=_collate)
    model = VSEModel(opt)
    start_epoch, best = 0, -float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"]); start_epoch = int(checkpoint.get("epoch", 0)); best = float(checkpoint.get("metrics", {}).get("Rsum", best))
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        metrics, sims = _evaluate(model, val_loader, device)
        print(json.dumps({"dataset": args.dataset, "split": eval_split, "metrics": metrics}, indent=2))
        if args.metrics_json:
            target = Path(args.metrics_json); target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({"dataset": args.dataset, "split": eval_split, "metrics": metrics}, indent=2) + "\n", encoding="utf-8")
    else:
        history = []; stale_epochs = 0
        for epoch in range(start_epoch, args.epochs):
            sampler.set_epoch(epoch); model.train_start(); losses = []
            for points, point_lengths, text, text_lengths, _, positions, _ in train_loader:
                # RoMa/BERT's CCL loss contains a fixed 8x8 identity mask.
                # The final sampler batch can be smaller, so it must be dropped.
                if points.shape[0] != args.batch_size:
                    continue
                points = points.to(device, non_blocking=True)
                point_lengths = point_lengths.to(device, non_blocking=True)
                text = text.to(device, non_blocking=True)
                positions = positions.to(device, non_blocking=True)
                model.logger = type("Logger", (), {"update": lambda *unused, **kwargs: None})()
                model.train_emb(points, text, text_lengths, image_lengths=point_lengths, pos=positions)
                # CCL is logged internally only; retain a finite progress marker.
                losses.append(0.0)
                if args.log_step and len(losses) % args.log_step == 0:
                    print(json.dumps({"epoch": epoch + 1, "batch": len(losses), "batches": len(train_loader)}), flush=True)
                if args.max_train_batches and len(losses) >= args.max_train_batches:
                    break
            if epoch == args.lr_update:
                for group in model.optimizer.param_groups: group["lr"] *= 0.1
            metrics = {"Rsum": float("nan")} if args.skip_eval else _evaluate(model, val_loader, device)[0]
            history.append({"epoch": epoch + 1, "train_batches": len(losses), "metrics": metrics})
            _save(output / "checkpoint_last.pth", epoch + 1, model, opt, metrics)
            if not args.skip_eval and metrics["Rsum"] > best:
                best = metrics["Rsum"]; stale_epochs = 0; _save(output / "model_best.pth", epoch + 1, model, opt, metrics)
            elif not args.skip_eval:
                stale_epochs += 1
            (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(history[-1]))
            if not args.skip_eval and args.early_stop_patience > 0 and stale_epochs >= args.early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}: validation Rsum did not improve for {args.early_stop_patience} epochs.")
                break
    if args.coarse_jsonl:
        if coarse_split != eval_split:
            val_bundle = load_roma_bundle(args.roma_data_root, args.dataset, coarse_split)
            val_pos = _positions_for_bundle(args.roma_data_root, args.dataset, coarse_split, val_bundle.feature_scene_ids)
            val_dataset = RoMaSceneCaptionDataset(val_bundle, val_pos, tokenizer)
            val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=_collate)
        metrics, sims = _evaluate(model, val_loader, device)
        query_rows = []
        # The protocol bundle preserves the source validation row order.
        key_prefix = args.query_key_prefix or {"3dllm": "3d_llm_scene", "scenedepict": "scene_depict_3d2t"}.get(args.dataset, args.dataset)
        for index, (caption, scene_id) in enumerate(zip(val_bundle.captions, val_bundle.scene_ids)):
            order = np.argsort(-sims[:, index], kind="stable")[:min(args.top_k, sims.shape[0])]
            query_rows.append({"key": f"{key_prefix}:{index:06d}", "query_uid": f"{key_prefix}:{index:06d}", "scene_id": scene_id, "gt_scene_id": scene_id, "description": caption, "dataset": args.dataset, "candidates": [{"scene_id": val_bundle.feature_scene_ids[int(i)], "score": float(sims[int(i), index])} for i in order]})
        out = Path(args.coarse_jsonl); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in query_rows), encoding="utf-8")
        print(json.dumps({"coarse_jsonl": str(out.resolve()), "queries": len(query_rows), "metrics": metrics}))


if __name__ == "__main__":
    main()
