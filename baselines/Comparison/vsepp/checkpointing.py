from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import torch


@dataclass(frozen=True)
class ResumeState:
    epoch: int
    best_score: float
    best_metrics: Dict[str, float]
    iterations: int


def build_checkpoint(*, epoch: int, model_state: object, optimizer: torch.optim.Optimizer, best_score: float, best_metrics: Mapping[str, float], iterations: int, config: Mapping[str, object], input_manifest: Mapping[str, object] | None = None) -> Dict[str, object]:
    return {
        "format_version": 2,
        "epoch": int(epoch),
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "best_score": float(best_score),
        "best_metrics": {key: float(value) for key, value in best_metrics.items()},
        "iterations": int(iterations),
        "config": dict(config),
        "input_manifest": dict(input_manifest or {}),
    }


def restore_checkpoint(checkpoint: Mapping[str, object], optimizer: torch.optim.Optimizer, *, weights_only: bool = False) -> ResumeState:
    if int(checkpoint.get("format_version", 0)) < 2:
        if not weights_only:
            raise ValueError("legacy checkpoint lacks optimizer state; use --weights_only")
        return ResumeState(0, 0.0, {}, 0)
    optimizer_state = checkpoint.get("optimizer")
    if not isinstance(optimizer_state, dict):
        raise ValueError("checkpoint is missing optimizer state")
    optimizer.load_state_dict(optimizer_state)
    raw_metrics = checkpoint.get("best_metrics", {})
    if not isinstance(raw_metrics, Mapping):
        raise ValueError("checkpoint best_metrics must be a mapping")
    return ResumeState(
        int(checkpoint.get("epoch", 0)),
        float(checkpoint.get("best_score", 0.0)),
        {key: float(value) for key, value in raw_metrics.items()},
        int(checkpoint.get("iterations", 0)),
    )
