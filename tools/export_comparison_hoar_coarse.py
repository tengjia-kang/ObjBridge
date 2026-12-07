#!/usr/bin/env python3
"""Export a RoMa-adapted comparison checkpoint to HOAR coarse JSONL."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from objbridge.hoar_export import export_coarse_jsonl  # noqa: E402


METHOD_ROOTS = {
    "CRCL": REPO_ROOT / "baselines/Comparison/CRCL/crcl-roma-adaptation",
    "ESA_BIGRU": REPO_ROOT / "baselines/Comparison/ESA/ESA_BIGRU",
    "ESA_BERT": REPO_ROOT / "baselines/Comparison/ESA/ESA_BERT",
    "RCL_SGRAF": REPO_ROOT / "baselines/Comparison/RCL/RCL-SGRAF",
    "VSE_INFTY": REPO_ROOT / "baselines/Comparison/vse_infty",
    "VSEPP": REPO_ROOT / "baselines/Comparison/vsepp",
}


def _prepare_root(method: str) -> Path:
    root = METHOD_ROOTS[method]
    sys.path.insert(0, str(root))
    return root


def _load_vocab(root: Path, opt, *, add_mask: bool = True):
    from transformers import BertTokenizer

    if opt.text_enc_type == "bert":
        from roma_config import require_bert_path

        opt.bert_path = str(require_bert_path(getattr(opt, "bert_path", "") or os.environ.get("BERT_PATH", "")))
        tokenizer = BertTokenizer.from_pretrained(opt.bert_path, local_files_only=True)
        opt.vocab_size = len(tokenizer.vocab)
        return tokenizer
    from roma_config import vocab_filename
    from lib.vocab import deserialize_vocab

    vocab = deserialize_vocab(str(Path(opt.vocab_path) / vocab_filename(opt.data_name)))
    if add_mask and hasattr(vocab, "add_word"):
        vocab.add_word("<mask>")
    opt.vocab_size = len(vocab)
    return vocab


def _export_crcl(args):
    _prepare_root("CRCL")
    import data
    from model.CRCL import CRCL
    from train_roma import encode_captions, encode_scenes, load_vocab
    from evaluation import shard_attn_scores

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    opt = checkpoint["opt"]
    opt.data_root = opt.data_path = args.data_root
    opt.vocab_path = args.vocab_path
    opt.workers = args.workers
    if os.environ.get("BERT_PATH"):
        opt.bert_path = os.environ["BERT_PATH"]
    opt.bert_learning_rate = float(getattr(opt, "bert_learning_rate", 3e-5))
    opt.bert_weight_decay = float(getattr(opt, "bert_weight_decay", 0.01))
    opt.bert_warmup_steps = int(getattr(opt, "bert_warmup_steps", 0))
    vocab = load_vocab(opt)
    loader = data.get_precomp_loader(args.data_root, args.split, vocab, opt, opt.batch_size, False, opt.workers)
    model = CRCL(opt)
    model.load_state_dict(checkpoint["model"])
    model.val_start()
    with torch.no_grad():
        scene_embs = encode_scenes(model, loader.dataset.images, opt.batch_size)
        caption_embs, caption_lengths = encode_captions(model, loader)
        scores = shard_attn_scores(model.base_model, scene_embs, caption_embs, caption_lengths, opt, shard_size=100).T
    return loader.dataset.captions, loader.dataset.scene_indices, loader.dataset.feature_scene_ids, scores, opt.text_enc_type


def _export_vsepp(args):
    _prepare_root("VSEPP")
    import data
    from model import VSE
    from train_roma import encode_scene_features, load_vocab
    from evaluation import encode_data

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    opt = checkpoint["opt"]
    opt.data_root = opt.data_path = args.data_root
    opt.vocab_path = args.vocab_path
    opt.workers = args.workers
    if os.environ.get("BERT_PATH"):
        opt.bert_path = os.environ["BERT_PATH"]
    vocab = load_vocab(opt)
    loader = data.get_precomp_loader(args.data_root, args.split, vocab, opt, opt.batch_size, False, opt.workers)
    model = VSE(opt)
    model.load_state_dict(checkpoint["model"])
    model.val_start()
    with torch.no_grad():
        _, caption_embs = encode_data(model, loader, getattr(opt, "log_step", 10**9), lambda _: None)
        scene_embs = encode_scene_features(model, loader.dataset.images, opt.batch_size)
    return loader.dataset.captions, loader.dataset.scene_indices, loader.dataset.feature_scene_ids, caption_embs.dot(scene_embs.T), opt.text_enc_type


def _export_vse_infty(args):
    _prepare_root("VSE_INFTY")
    from lib.datasets import image_caption
    from lib.evaluation import LogCollector, compute_sim, encode_data
    from lib.vse import VSEModel

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    opt = checkpoint["opt"]
    opt.data_root = opt.data_path = args.data_root
    opt.vocab_path = args.vocab_path
    opt.workers = args.workers
    if os.environ.get("BERT_PATH"):
        opt.bert_path = os.environ["BERT_PATH"]
    opt.bert_learning_rate = float(getattr(opt, "bert_learning_rate", 3e-5))
    opt.bert_warmup_steps = int(getattr(opt, "bert_warmup_steps", 0))
    vocab = _load_vocab(METHOD_ROOTS["VSE_INFTY"], opt, add_mask=False)
    loader = image_caption.get_test_loader(args.split, opt.data_name, vocab, opt.batch_size, opt.workers, opt)
    model = VSEModel(opt)
    if not model.is_data_parallel:
        model.make_data_parallel()
    model.load_state_dict(checkpoint["model"])
    model.val_start()
    model.logger = LogCollector()
    with torch.no_grad():
        image_embs, caption_embs = encode_data(model, loader, log_step=10**9, logging=lambda _: None)
    scene_rows = [loader.dataset.scene_indices.index(scene) for scene in dict.fromkeys(loader.dataset.scene_indices)]
    scores = compute_sim(image_embs[scene_rows], caption_embs).T
    return loader.dataset.captions, loader.dataset.scene_indices, loader.dataset.feature_scene_ids, scores, opt.text_enc_type


def _export_rcl_sgraf(args):
    _prepare_root("RCL_SGRAF")
    import logging
    from data import get_test_loader
    from evaluation import encode_data, shard_attn_scores
    from eval_roma import configure_roma_options, load_vocabulary
    from model import SGRAF

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    namespace = argparse.Namespace(
        data_name=args.dataset, data_root=args.data_root, vocab_path=args.vocab_path,
        text_enc_type=getattr(checkpoint["opt"], "text_enc_type", "bigru"),
        bert_path=os.environ.get("BERT_PATH", ""), batch_size=args.batch_size, workers=args.workers,
    )
    opt = configure_roma_options(checkpoint["opt"], namespace)
    vocabulary = load_vocabulary(opt)
    model = SGRAF(opt)
    model.load_state_dict(checkpoint["model"])
    loader = get_test_loader(args.split, opt.data_name, vocabulary, opt.batch_size, opt.workers, opt)
    with torch.no_grad():
        image_embs, caption_embs, caption_lengths = encode_data(model, loader, logging.info)
        scene_rows = [loader.dataset.scene_indices.index(scene) for scene in dict.fromkeys(loader.dataset.scene_indices)]
        scores = shard_attn_scores(model, image_embs[scene_rows], caption_embs, caption_lengths, opt, shard_size=100).T
    return loader.dataset.captions, loader.dataset.scene_indices, loader.dataset.feature_scene_ids, scores, opt.text_enc_type


def _export_esa(args, method: str):
    root = _prepare_root(method)
    sys.path.insert(0, str(root.parent))
    from lib.datasets import image_caption
    from lib.evaluation import compute_sim, encode_data
    from lib.vse import VSEModel

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    opt = checkpoint["opt"]
    opt.data_root = opt.data_path = args.data_root
    opt.vocab_path = args.vocab_path
    opt.workers = args.workers
    if os.environ.get("BERT_PATH"):
        opt.bert_path = os.environ["BERT_PATH"]
    opt.text_enc_type = "bert" if method == "ESA_BERT" else "bigru"
    vocab = _load_vocab(root, opt) if opt.text_enc_type == "bert" else None
    if vocab is None:
        from lib.vocab import deserialize_vocab

        vocab_name = "nr3d_vocab.json" if opt.data_name == "nr3d" else "my_data_vocab.json"
        vocab = deserialize_vocab(str(Path(opt.vocab_path) / vocab_name))
        vocab.add_word("<mask>")
        opt.vocab_size = len(vocab)
    loader = image_caption.get_test_loader(args.split, opt.data_name, vocab, opt.batch_size, opt.workers, opt)
    model = VSEModel(opt)
    if opt.text_enc_type == "bert" and not model.is_data_parallel:
        model.make_data_parallel()
    model.load_state_dict(checkpoint["model"])
    model.val_start()
    with torch.no_grad():
        if method == "ESA_BERT":
            image_embs, caption_embs = encode_data(model, loader, getattr(opt, "log_step", 10**9), lambda _: None, backbone=getattr(opt, "precomp_enc_type", "") == "backbone")
        else:
            image_embs, caption_embs = encode_data(model, loader, getattr(opt, "log_step", 10**9), lambda _: None)
    scene_rows = [loader.dataset.scene_indices.index(scene) for scene in dict.fromkeys(loader.dataset.scene_indices)]
    scores = compute_sim(image_embs[scene_rows], caption_embs).T
    return loader.dataset.captions, loader.dataset.scene_indices, loader.dataset.feature_scene_ids, scores, opt.text_enc_type


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(METHOD_ROOTS))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True, choices=("scanrefer", "nr3d", "3dllm", "scenedepict"))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--vocab-path", default=str(REPO_ROOT / "data/vocab"))
    parser.add_argument("--query-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--metadata-json", required=True)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset == 'nr3d' and args.split == 'test':
        from repair_nr3d_test_protocol import assert_valid_nr3d_test
        assert_valid_nr3d_test(args.data_root)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(int(args.device.split(":")[-1]))
    exporters = {
        "CRCL": _export_crcl,
        "ESA_BIGRU": lambda value: _export_esa(value, "ESA_BIGRU"),
        "ESA_BERT": lambda value: _export_esa(value, "ESA_BERT"),
        "RCL_SGRAF": _export_rcl_sgraf,
        "VSE_INFTY": _export_vse_infty,
        "VSEPP": _export_vsepp,
    }
    captions, caption_indices, feature_scene_ids, scores, text_encoder = exporters[args.method](args)
    caption_scene_ids = [str(feature_scene_ids[int(index)]) for index in caption_indices]
    metadata = export_coarse_jsonl(
        method=args.method, checkpoint=args.checkpoint, dataset=args.dataset, text_encoder=text_encoder,
        query_jsonl=args.query_jsonl, output_jsonl=args.output_jsonl, metadata_json=args.metadata_json,
        captions=captions, caption_scene_ids=caption_scene_ids, feature_scene_ids=feature_scene_ids,
        caption_by_scene_scores=scores, top_k=args.top_k,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
