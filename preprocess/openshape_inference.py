"""Official OpenShape PointBERT inference helpers for R3Bridge ablations."""
from __future__ import annotations

import hashlib
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np


EMBED_DIM = 1280
OPENSHAPE_MODEL = "openshape-pointbert-vitg14-rgb"
OPENSHAPE_TEXT_MODEL = "ViT-bigG-14/laion2b_s39b_b160k"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_runtime(openshape_root: Path, cache_root: Path) -> None:
    """Expose only the PointBERT part of the official OpenShape repository."""
    openshape_root = openshape_root.resolve()
    source_root = openshape_root / "src"
    pointnet2_root = openshape_root.parent / "Uni3D" / "dependencies" / "Pointnet2_PyTorch" / "pointnet2_ops_lib"
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if not pointnet2_root.is_dir():
        raise FileNotFoundError(pointnet2_root)
    for path in (str(source_root), str(pointnet2_root)):
        if path not in sys.path:
            sys.path.insert(0, path)
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(cache_root / "torch_extensions"))
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")


def _install_torch_redstone_shim() -> None:
    """Implement the two small torch_redstone helpers used by PointBERT."""
    if "torch_redstone" in sys.modules:
        return
    import torch
    import torch.nn as nn

    module = types.ModuleType("torch_redstone")

    class Lambda(nn.Module):
        def __init__(self, function):
            super().__init__()
            self.function = function

        def forward(self, value):
            return self.function(value)

    def supercat(values, dim):
        maximum_ndim = max(value.ndim for value in values)
        prepared = []
        for value in values:
            while value.ndim < maximum_ndim:
                value = value.unsqueeze(0)
            prepared.append(value)
        expanded = []
        for value in prepared:
            shape = list(value.shape)
            reference = prepared[-1].shape
            for axis in range(maximum_ndim):
                normalized_axis = axis if dim >= 0 else maximum_ndim + dim
                if axis != normalized_axis and shape[axis] == 1 and reference[axis] != 1:
                    shape[axis] = reference[axis]
            expanded.append(value.expand(*shape))
        return torch.cat(expanded, dim=dim)

    module.Lambda = Lambda
    module.supercat = supercat
    sys.modules["torch_redstone"] = module


def _install_dgl_fps_shim() -> None:
    """Use the project PointNet2 CUDA FPS kernel in place of DGL's helper."""
    if "dgl" in sys.modules:
        return
    from pointnet2_ops import pointnet2_utils

    dgl = types.ModuleType("dgl")
    geometry = types.ModuleType("dgl.geometry")

    def farthest_point_sampler(points, npoints):
        return pointnet2_utils.furthest_point_sample(points.float().contiguous(), npoints)

    geometry.farthest_point_sampler = farthest_point_sampler
    dgl.geometry = geometry
    sys.modules["dgl"] = dgl
    sys.modules["dgl.geometry"] = geometry


def l2_normalize(features):
    import torch.nn.functional as functional

    return functional.normalize(features, dim=-1, p=2)


def _load_pointbert_module(models_root: Path):
    """Load only the upstream PointBERT module, bypassing sparse-conv factories."""
    import importlib.util
    namespace = "_objbridge_openshape_" + hashlib.sha256(str(models_root.resolve()).encode()).hexdigest()[:12]
    package = types.ModuleType(namespace)
    package.__path__ = [str(models_root.resolve())]
    sys.modules.setdefault(namespace, package)
    name = namespace + ".ppat"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, models_root / "ppat.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def load_openshape_pointbert(*, openshape_root: Path, checkpoint: Path, cache_root: Path, device: str):
    """Load the official RGB PointBERT checkpoint plus its aligned OpenCLIP tower."""
    configure_runtime(openshape_root, cache_root)
    _install_torch_redstone_shim()
    _install_dgl_fps_shim()
    import torch
    import open_clip
    pointbert = _load_pointbert_module(openshape_root.resolve() / "src" / "models")

    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    openclip_checkpoint = os.environ.get("OPENSHAPE_OPENCLIP_CHECKPOINT")
    if not openclip_checkpoint or not Path(openclip_checkpoint).is_file():
        raise FileNotFoundError("Set OPENSHAPE_OPENCLIP_CHECKPOINT to the local OpenCLIP ViT-bigG-14 checkpoint")
    original_factory = open_clip.create_model_and_transforms

    def local_openclip_factory(model_name, pretrained=None, *args, **kwargs):
        if model_name == "ViT-bigG-14":
            pretrained = openclip_checkpoint
        return original_factory(model_name, pretrained=pretrained, *args, **kwargs)

    open_clip.create_model_and_transforms = local_openclip_factory
    try:
        config = SimpleNamespace(model=SimpleNamespace(name="PointBERT", scaling=4, in_channel=6, out_channel=EMBED_DIM))
        point_model = pointbert.make(config)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        if not isinstance(state, dict):
            raise ValueError(f"unsupported OpenShape checkpoint payload: {checkpoint}")
        state = {str(key).removeprefix("module."): value for key, value in state.items()}
        incompatible = point_model.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys or incompatible.missing_keys:
            raise RuntimeError(
                "OpenShape PointBERT checkpoint/model mismatch: "
                f"unexpected={incompatible.unexpected_keys[:5]}, missing={incompatible.missing_keys[:5]}"
            )
        text_model, _, _ = open_clip.create_model_and_transforms("ViT-bigG-14", pretrained="laion2b_s39b_b160k")
    finally:
        open_clip.create_model_and_transforms = original_factory
    resolved_device = torch.device(device)
    point_model = point_model.to(resolved_device).eval()
    text_model = text_model.half().to(resolved_device).eval()
    return point_model, text_model, resolved_device, {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "model": OPENSHAPE_MODEL,
        "text_model": OPENSHAPE_TEXT_MODEL,
        "openclip_checkpoint": str(Path(openclip_checkpoint).resolve()),
        "embedding_dim": EMBED_DIM,
        "point_precision": "fp32",
        "text_precision": "fp16",
    }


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


def encode_points(point_model, points):
    return point_model(points[..., :3].float(), points.float())


def encode_text(text_model, phrases, device):
    import open_clip

    tokens = open_clip.tokenizer.tokenize(phrases).to(device)
    return text_model.encode_text(tokens)
