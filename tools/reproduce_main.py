#!/usr/bin/env python3
"""Recompute the frozen 56-cell ObjBridge main matrix from released caches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from objbridge.core import DATASETS, ENCODERS, METHODS, combine_views, mean_metric, metrics, ranks, select_alpha

EXPECTED_MACRO = {
    "coarse": {"R@1": 7.01, "R@5": 23.43, "R@10": 35.93, "Rsum": 66.37, "MRR": 0.1643},
    "objbridge": {"R@1": 9.83, "R@5": 30.20, "R@10": 44.53, "Rsum": 84.56, "MRR": 0.2081},
}


def cache_paths(root: Path, dataset: str, method: str, encoder: str, split: str) -> tuple[Path, Path]:
    base = root / "main" / "caches" / dataset / method / encoder
    return base / f"{split}_context.jsonl", base / f"{split}_target.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-expected-check", action="store_true",
                        help="Do not compare the reproduced macro values with the release record.")
    args = parser.parse_args()
    records = []
    for dataset in DATASETS:
        for method in METHODS:
            for encoder in ENCODERS:
                val_context, val_target = cache_paths(args.artifacts, dataset, method, encoder, "val")
                test_context, test_target = cache_paths(args.artifacts, dataset, method, encoder, "test")
                val_rows = combine_views(val_context, val_target)
                test_rows = combine_views(test_context, test_target)
                alpha, curve = select_alpha(val_rows)
                coarse = metrics(ranks(test_rows, 0.0))
                bridge = metrics(ranks(test_rows, alpha))
                records.append({
                    "dataset": dataset, "retriever": method, "encoder": encoder,
                    "proposal_source": "oneformer3d", "foundation_model": "openshape",
                    "parser": "released_canonical_targets", "beta": 0.5, "lifting": "max",
                    "alpha": alpha, "gallery_mode": "full", "fusion": "raw",
                    "coarse": coarse, "objbridge": bridge,
                    "delta": {key: bridge[key] - coarse[key] for key in ("R@1", "R@5", "R@10", "Rsum", "MRR")},
                    "alpha_curve": curve,
                })
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "protocol": {
            "candidate_scope": "all_split_scenes", "fusion": "raw", "beta": 0.5,
            "lifting": "max", "alpha_selection": "validation Rsum; tie-break MRR, R@1, smaller alpha",
        },
        "records": records,
        "macro": {"coarse": mean_metric(records, "coarse"), "objbridge": mean_metric(records, "objbridge")},
    }
    if not args.skip_expected_check:
        for system, expected in EXPECTED_MACRO.items():
            for metric, reference in expected.items():
                if abs(result["macro"][system][metric] - reference) > 5e-3:
                    raise ValueError(
                        f"reproduction mismatch for {system} {metric}: "
                        f"{result['macro'][system][metric]:.6f} != {reference:.6f}"
                    )
        if sum(row["delta"]["Rsum"] >= -1e-10 for row in records) != len(records):
            raise ValueError("expected non-degradation was not reproduced in every configuration")
    (args.output / "main_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"records": len(records), "macro": result["macro"]}, indent=2))


if __name__ == "__main__":
    main()
