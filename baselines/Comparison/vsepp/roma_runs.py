from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class RunPreset:
    epochs: int
    learning_rate: float
    lr_update: int
    batch_size: int


RUN_PRESETS = {
    ("scenedepict", "bigru"): RunPreset(1000, 3e-4, 20, 8),
    ("scenedepict", "bert"): RunPreset(15, 3e-4, 20, 8),
    ("scanrefer", "bigru"): RunPreset(300, 3e-4, 14, 8),
    ("scanrefer", "bert"): RunPreset(15, 3e-4, 14, 8),
    ("nr3d", "bigru"): RunPreset(800, 3e-4, 14, 8),
    ("nr3d", "bert"): RunPreset(15, 3e-4, 14, 8),
    ("3dllm", "bigru"): RunPreset(1000, 3e-5, 14, 8),
    ("3dllm", "bert"): RunPreset(15, 3e-4, 14, 8),
}


def format_markdown_metrics(dataset: str, text_encoder: str, metrics: Mapping[str, float]) -> str:
    headers = ["Dataset", "Text", "R@1", "R@5", "R@10", "R@30", "Rsum", "MedR", "MeanR", "MRR"]
    keys = ["R@1", "R@5", "R@10", "R@30", "Rsum", "MedR", "MeanR", "MRR"]
    values = [dataset, text_encoder, *(f"{float(metrics[key]):.2f}" for key in keys)]
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n| " + " | ".join(values) + " |\n"
