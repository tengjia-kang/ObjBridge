"""Shared ULIP-2 PointBERT inference helpers for the R3Bridge backbone ablation."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ULIP_MODEL = "ULIP2_PointBERT_Colored"
ULIP_TEXT_MODEL = "ViT-bigG-14/laion2b_s39b_b160k"
EMBED_DIM = 1280


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_runtime(ulip_root: Path, cache_root: Path) -> None:
    """Expose ULIP and PointNet2 source trees without modifying either package."""
    ulip_root = ulip_root.resolve()
    pointnet2_root = ulip_root.parent / "Uni3D" / "dependencies" / "Pointnet2_PyTorch" / "pointnet2_ops_lib"
    if not ulip_root.is_dir():
        raise FileNotFoundError(ulip_root)
    if not pointnet2_root.is_dir():
        raise FileNotFoundError(pointnet2_root)
    for path in (str(ulip_root), str(pointnet2_root)):
        if path not in sys.path:
            sys.path.insert(0, path)
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(cache_root / "torch_extensions"))


def install_torch_compatibility_shim() -> None:
    """Provide the small torch._six surface used by ULIP's legacy data module."""
    import types

    if "torch._six" not in sys.modules:
        legacy = types.ModuleType("torch._six")
        legacy.string_classes = (str,)
        sys.modules["torch._six"] = legacy


def load_ulip2_pointbert(
    *, ulip_root: Path, checkpoint: Path, cache_root: Path, device: str, precision: str = "fp16"
):
    """Load the official ULIP2 PointBERT colored checkpoint for paired inference."""
    configure_runtime(ulip_root, cache_root)
    import torch

    install_torch_compatibility_shim()

    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    previous_cwd = Path.cwd()
    try:
        # ULIP's factory resolves its PointBERT YAML from the repository root.
        os.chdir(ulip_root)
        # ULIP hard-codes an OpenCLIP registry tag.  Permit a pre-downloaded
        # official checkpoint so slow/redirecting Hub transfers are not
        # repeated for every process.
        openclip_checkpoint = os.environ.get("ULIP_OPENCLIP_CHECKPOINT")
        if openclip_checkpoint:
            import open_clip

            original_factory = open_clip.create_model_and_transforms

            def local_pretrained_factory(model_name, pretrained=None, *args, **kwargs):
                if model_name == "ViT-bigG-14":
                    pretrained = openclip_checkpoint
                return original_factory(model_name, pretrained=pretrained, *args, **kwargs)

            open_clip.create_model_and_transforms = local_pretrained_factory
        from models.ULIP_models import ULIP2_PointBERT_Colored

        model = ULIP2_PointBERT_Colored(SimpleNamespace())
    finally:
        os.chdir(previous_cwd)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise ValueError(f"unsupported ULIP checkpoint payload: {checkpoint}")
    state = {str(key).removeprefix("module."): value for key, value in state.items()}
    incompatible = model.load_state_dict(state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing_non_clip = [key for key in incompatible.missing_keys if not key.startswith("open_clip_model.")]
    if unexpected or missing_non_clip:
        raise RuntimeError(
            "ULIP checkpoint/model mismatch: "
            f"unexpected={unexpected[:5]}, missing_non_clip={missing_non_clip[:5]}"
        )
    if precision not in {"fp16", "fp32"}:
        raise ValueError(f"unsupported ULIP precision: {precision}")
    resolved_device = torch.device(device)
    if precision == "fp16":
        model = model.half()
    model = model.to(resolved_device).eval()
    return model, resolved_device, {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "model": ULIP_MODEL,
        "text_model": ULIP_TEXT_MODEL,
        "embedding_dim": EMBED_DIM,
        "precision": precision,
        "missing_open_clip_keys": len(incompatible.missing_keys),
    }


def l2_normalize(features):
    import torch.nn.functional as functional

    return functional.normalize(features, dim=-1, p=2)


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    xyz = xyz.astype(np.float32, copy=True)
    xyz -= xyz.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(xyz, axis=1).max(initial=0.0))
    if scale > 0:
        xyz /= scale
    return xyz


def sample_xyzrgb(xyz: np.ndarray, rgb: np.ndarray | None, npoints: int, seed: int) -> np.ndarray:
    if len(xyz) == 0:
        raise ValueError("cannot encode an empty point cloud")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(xyz), npoints, replace=len(xyz) < npoints)
    sampled_xyz = normalize_xyz(xyz[indices])
    sampled_rgb = np.full_like(sampled_xyz, 0.4, dtype=np.float32) if rgb is None else rgb[indices].astype(np.float32) / 255.0
    return np.concatenate((sampled_xyz, sampled_rgb), axis=1).astype(np.float32)
