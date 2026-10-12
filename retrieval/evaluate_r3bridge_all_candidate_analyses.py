#!/usr/bin/env python3
"""Run paper analyses on the raw full-split-candidate R3Bridge matrix."""
from __future__ import annotations

import argparse
import csv
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np


DATASETS = ("scanrefer", "scenedepict", "sr3d", "nr3d")
METHODS = ("vsepp", "vse_infty", "chan", "esa", "rcl_sgraf", "crcl", "roma")
ENCODERS = ("bigru", "bert")
METRICS = ("R@1", "R@5", "R@10", "Rsum", "MRR")
VARIANTS = {
    "Coarse": (0.5, 0.0),
    "Object Full": (0.0, 1.0),
    "Object Target": (1.0, 1.0),
    "Object Dual": (0.5, 1.0),
    "Full bridge": (0.0, None),
    "Target bridge": (1.0, None),
    "R3Bridge Dual": (0.5, None),
}


def jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_split(full_path: Path, target_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coarse, full, target, gt = [], [], [], []
    full_rows, target_rows = jsonl(full_path), jsonl(target_path)
    count = 0
    sentinel = object()
    for left, right in zip_longest(full_rows, target_rows, fillvalue=sentinel):
        if left is sentinel or right is sentinel:
            raise ValueError(f"{full_path}: Full/Target cache row counts differ")
        count += 1
        if (left["key"], left["gt_scene_id"]) != (right["key"], right["gt_scene_id"]):
            raise ValueError(f"{full_path}: Full/Target query alignment differs")
        lc, rc = left["candidates"], right["candidates"]
        if len(lc) != len(rc):
            raise ValueError(f"{full_path}: Full/Target candidate counts differ")
        for a, b in zip(lc, rc):
            if (a["scene_id"], a["coarse_rank"], a["coarse_score"]) != (
                b["scene_id"], b["coarse_rank"], b["coarse_score"]
            ):
                raise ValueError(f"{full_path}: Full/Target candidate alignment differs")
        gt.append(next(i for i, item in enumerate(lc) if item["scene_id"] == left["gt_scene_id"]))
        coarse.append([float(item["coarse_score"]) for item in lc])
        full.append([float(item["target_score"]) for item in lc])
        target.append([float(item["target_score"]) for item in rc])
    if not count:
        raise ValueError(f"{full_path}: empty cache")
    return (
        np.asarray(coarse, dtype=np.float32),
        np.asarray(full, dtype=np.float32),
        np.asarray(target, dtype=np.float32),
        np.asarray(gt, dtype=np.int32),
    )


def load_cell(root: Path, dataset: str, method: str, encoder: str) -> dict:
    base = root / "caches" / dataset / method / encoder
    return {
        "dataset": dataset,
        "method": method,
        "encoder": encoder,
        "val": load_split(base / "val_full.jsonl", base / "val_target.jsonl"),
        "test": load_split(base / "test_full.jsonl", base / "test_target.jsonl"),
    }


def normalize(values: np.ndarray, rule: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if rule == "raw":
        return values
    if rule == "minmax":
        lo, hi = values.min(axis=1, keepdims=True), values.max(axis=1, keepdims=True)
        return np.divide(values - lo, hi - lo, out=np.zeros_like(values), where=hi > lo)
    if rule == "zscore":
        mean, std = values.mean(axis=1, keepdims=True), values.std(axis=1, keepdims=True)
        return np.divide(values - mean, std, out=np.zeros_like(values), where=std > 1e-12)
    if rule == "rank":
        order = np.argsort(-values, axis=1, kind="stable")
        ranks = np.empty_like(order)
        ranks[np.arange(len(values))[:, None], order] = np.arange(values.shape[1])[None, :]
        return 1.0 - ranks / max(values.shape[1] - 1, 1)
    raise ValueError(rule)


def rank(scores: np.ndarray, gt: np.ndarray) -> np.ndarray:
    gt_scores = scores[np.arange(len(gt)), gt]
    higher = (scores > gt_scores[:, None]).sum(axis=1)
    earlier = (
        (scores == gt_scores[:, None])
        & (np.arange(scores.shape[1])[None, :] < gt[:, None])
    ).sum(axis=1)
    return 1 + higher + earlier


def metrics(ranks: np.ndarray) -> dict[str, float]:
    result = {f"R@{k}": float((ranks <= k).mean() * 100.0) for k in (1, 5, 10)}
    result["Rsum"] = sum(result[f"R@{k}"] for k in (1, 5, 10))
    result["MRR"] = float((1.0 / ranks).mean())
    return result


def evaluate(split: tuple[np.ndarray, ...], alpha: float, beta: float, rule: str) -> dict[str, float]:
    return metrics(evaluate_ranks(split, alpha, beta, rule))


def evaluate_ranks(
    split: tuple[np.ndarray, ...], alpha: float, beta: float, rule: str
) -> np.ndarray:
    coarse, full, target, gt = split
    c, f, t = (normalize(values, rule) for values in (coarse, full, target))
    scores = (1.0 - alpha) * c + alpha * ((1.0 - beta) * f + beta * t)
    return rank(scores, gt)


def select_alpha(split: tuple[np.ndarray, ...], beta: float, rule: str) -> tuple[float, dict[str, float]]:
    best = None
    for alpha in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        value = evaluate(split, float(alpha), beta, rule)
        key = (value["Rsum"], value["MRR"], value["R@1"], -float(alpha))
        if best is None or key > best[0]:
            best = (key, float(alpha), value)
    assert best is not None
    return best[1], best[2]


def macro(records: list[dict]) -> dict[str, float]:
    return {metric: float(np.mean([float(row[metric]) for row in records])) for metric in METRICS}


def grouped(records: list[dict], key: str) -> list[dict]:
    output = []
    for value in dict.fromkeys(row[key] for row in records):
        selected = [row for row in records if row[key] == value]
        output.append({key: value, "settings": len(selected), **macro(selected)})
    return output


def write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(records[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def markdown_table(title: str, group_key: str, records: list[dict]) -> list[str]:
    lines = [f"## {title}", "", f"| {group_key} | Settings | R@1 | R@5 | R@10 | Rsum | MRR |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        lines.append(
            f"| {row[group_key]} | {row['settings']} | {row['R@1']:.2f} | {row['R@5']:.2f} | "
            f"{row['R@10']:.2f} | {row['Rsum']:.2f} | {row['MRR']:.4f} |"
        )
    return lines


def delta_metrics(reference: np.ndarray, treatment: np.ndarray) -> dict[str, float]:
    output = {
        f"R@{k}": float(
            100.0 * ((treatment <= k).astype(float) - (reference <= k).astype(float)).mean()
        )
        for k in (1, 5, 10)
    }
    output["Rsum"] = sum(output[f"R@{k}"] for k in (1, 5, 10))
    output["MRR"] = float((1.0 / treatment - 1.0 / reference).mean())
    return output


def bootstrap_delta(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    samples: int,
    seed: int,
) -> dict:
    """Paired query bootstrap with a shared resample across settings.

    Every pair in a group must cover the same ordered query set. Sharing the
    sampled query indices preserves the fact that retrievers evaluate the same
    language queries instead of treating the 14 settings as independent data.
    """
    if not pairs:
        raise ValueError("bootstrap group is empty")
    query_count = len(pairs[0][0])
    if any(len(left) != query_count or len(right) != query_count for left, right in pairs):
        raise ValueError("bootstrap group query counts differ")
    point = macro([delta_metrics(left, right) for left, right in pairs])
    rng = np.random.default_rng(seed)
    draws = {metric: np.empty(samples, dtype=np.float32) for metric in METRICS}
    chunk = 250
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        indices = rng.integers(0, query_count, size=(stop - start, query_count))
        per_setting = {metric: [] for metric in METRICS}
        for left, right in pairs:
            for k in (1, 5, 10):
                values = 100.0 * (
                    (right <= k).astype(np.float32) - (left <= k).astype(np.float32)
                )
                per_setting[f"R@{k}"].append(values[indices].mean(axis=1))
            reciprocal = 1.0 / right - 1.0 / left
            per_setting["MRR"].append(reciprocal[indices].mean(axis=1))
        for metric in ("R@1", "R@5", "R@10", "MRR"):
            draws[metric][start:stop] = np.stack(per_setting[metric], axis=0).mean(axis=0)
        draws["Rsum"][start:stop] = (
            draws["R@1"][start:stop]
            + draws["R@5"][start:stop]
            + draws["R@10"][start:stop]
        )
    return {
        "settings": len(pairs),
        "queries": query_count,
        "samples": samples,
        "seed": seed,
        "delta": point,
        "ci95": {
            metric: [float(value) for value in np.quantile(draws[metric], (0.025, 0.975))]
            for metric in METRICS
        },
    }


def stratified_bootstrap_delta(
    pairs_by_dataset: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    samples: int,
    seed: int,
) -> dict:
    dataset_results = {
        dataset: bootstrap_delta(pairs, samples, seed + offset)
        for offset, (dataset, pairs) in enumerate(pairs_by_dataset.items())
    }
    point = {
        metric: float(np.mean([value["delta"][metric] for value in dataset_results.values()]))
        for metric in METRICS
    }
    rng = np.random.default_rng(seed + 100)
    draws = {metric: np.empty(samples, dtype=np.float32) for metric in METRICS}
    chunk = 250
    datasets = list(pairs_by_dataset)
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        per_dataset = {metric: [] for metric in METRICS}
        for dataset in datasets:
            pairs = pairs_by_dataset[dataset]
            query_count = len(pairs[0][0])
            indices = rng.integers(0, query_count, size=(stop - start, query_count))
            per_setting = {metric: [] for metric in METRICS}
            for left, right in pairs:
                for k in (1, 5, 10):
                    values = 100.0 * (
                        (right <= k).astype(np.float32) - (left <= k).astype(np.float32)
                    )
                    per_setting[f"R@{k}"].append(values[indices].mean(axis=1))
                reciprocal = 1.0 / right - 1.0 / left
                per_setting["MRR"].append(reciprocal[indices].mean(axis=1))
            for metric in ("R@1", "R@5", "R@10", "MRR"):
                per_dataset[metric].append(np.stack(per_setting[metric], axis=0).mean(axis=0))
        for metric in ("R@1", "R@5", "R@10", "MRR"):
            draws[metric][start:stop] = np.stack(per_dataset[metric], axis=0).mean(axis=0)
        draws["Rsum"][start:stop] = (
            draws["R@1"][start:stop]
            + draws["R@5"][start:stop]
            + draws["R@10"][start:stop]
        )
    return {
        "datasets": dataset_results,
        "macro": {
            "settings": sum(len(value) for value in pairs_by_dataset.values()),
            "samples": samples,
            "seed": seed,
            "delta": point,
            "ci95": {
                metric: [float(value) for value in np.quantile(draws[metric], (0.025, 0.975))]
                for metric in METRICS
            },
        },
    }


def write_heatmap(path: Path, records: list[dict]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels = [f"{method} {encoder}" for method in METHODS for encoder in ENCODERS]
    values = np.full((len(labels), len(DATASETS)), np.nan, dtype=float)
    lookup = {(method, encoder): idx for idx, (method, encoder) in enumerate(
        (item for method in METHODS for item in ((method, "bigru"), (method, "bert")))
    )}
    for row in records:
        values[lookup[(row["method"], row["encoder"])], DATASETS.index(row["dataset"])] = row[
            "delta_rsum"
        ]
    limit = max(abs(float(np.nanmin(values))), abs(float(np.nanmax(values))), 1e-6)
    height = max(5.0, 0.38 * len(labels))
    figure, axis = plt.subplots(figsize=(7.2, height))
    image = axis.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(len(DATASETS)), DATASETS)
    axis.set_yticks(range(len(labels)), labels)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, f"{values[row, column]:+.2f}", ha="center", va="center", fontsize=8)
    axis.set_title("R3Bridge gain over coarse retrieval (Delta Rsum)")
    figure.colorbar(image, ax=axis, label="Delta Rsum")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def write_curve(
    path: Path,
    records: list[dict],
    x_key: str,
    title: str,
    x_label: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axis = plt.subplots(figsize=(5.4, 3.6))
    axis.plot(
        [float(row[x_key]) for row in records],
        [float(row["Rsum"]) for row in records],
        marker="o",
        linewidth=2,
        color="#1f6f8b",
    )
    axis.set_xlabel(x_label)
    axis.set_ylabel("Rsum")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260729)
    args = parser.parse_args()
    root = args.matrix_root.resolve()
    out = (args.output_dir or root / "analysis" / "core").resolve()
    out.mkdir(parents=True, exist_ok=True)

    cells = [
        load_cell(root, dataset, method, encoder)
        for dataset in DATASETS
        for method in METHODS
        for encoder in ENCODERS
    ]
    variant_records, beta_records, normalization_records, alpha_records = [], [], [], []
    tuned_beta_records = []
    rank_pairs_by_dataset = {dataset: [] for dataset in DATASETS}
    heatmap_records = []
    for cell in cells:
        identity = {key: cell[key] for key in ("dataset", "method", "encoder")}
        for name, (beta, forced_alpha) in VARIANTS.items():
            alpha = forced_alpha
            if alpha is None:
                alpha = select_alpha(cell["val"], beta, "raw")[0]
            value = evaluate(cell["test"], alpha, beta, "raw")
            variant_records.append({"variant": name, **identity, "alpha": alpha, "beta": beta, **value})

        beta_candidates = []
        for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
            alpha, val_value = select_alpha(cell["val"], beta, "raw")
            test_value = evaluate(cell["test"], alpha, beta, "raw")
            row = {**identity, "beta": beta, "alpha": alpha, **test_value}
            beta_records.append(row)
            key = (val_value["Rsum"], val_value["MRR"], val_value["R@1"], -abs(beta - 0.5), -alpha)
            beta_candidates.append((key, row))
        tuned_beta_records.append({"strategy": "Val-tuned beta", **max(beta_candidates, key=lambda item: item[0])[1]})

        for rule in ("raw", "minmax", "zscore", "rank"):
            alpha = select_alpha(cell["val"], 0.5, rule)[0]
            value = evaluate(cell["test"], alpha, 0.5, rule)
            normalization_records.append({**identity, "normalization": rule, "alpha": alpha, **value})

        for alpha in np.round(np.arange(0.0, 1.0001, 0.1), 1):
            value = evaluate(cell["test"], float(alpha), 0.5, "raw")
            alpha_records.append({**identity, "alpha": float(alpha), **value})
        selected_alpha = select_alpha(cell["val"], 0.5, "raw")[0]
        coarse_ranks = evaluate_ranks(cell["test"], 0.0, 0.5, "raw")
        treatment_ranks = evaluate_ranks(cell["test"], selected_alpha, 0.5, "raw")
        rank_pairs_by_dataset[cell["dataset"]].append((coarse_ranks, treatment_ranks))
        heatmap_records.append(
            {
                **identity,
                "alpha": selected_alpha,
                "delta_rsum": delta_metrics(coarse_ranks, treatment_ranks)["Rsum"],
            }
        )

    report_records = json.loads(
        (root / "report" / "all_candidates_results.json").read_text(encoding="utf-8")
    )["records"]
    deltas = np.asarray([float(row["delta"]["Rsum"]) for row in report_records])
    stability = {
        "settings": len(deltas),
        "mean_delta_rsum": float(deltas.mean()),
        "median_delta_rsum": float(np.median(deltas)),
        "positive_rate": float((deltas > 0).mean()),
        "non_degradation_rate": float((deltas >= 0).mean()),
        "minimum_delta_rsum": float(deltas.min()),
        "maximum_delta_rsum": float(deltas.max()),
    }
    bootstrap = stratified_bootstrap_delta(
        rank_pairs_by_dataset, args.bootstrap_samples, args.bootstrap_seed
    )

    beta_macro = grouped(beta_records, "beta")
    fixed = next(row for row in beta_macro if row["beta"] == 0.5)
    tuned = {"strategy": "Val-tuned beta", "settings": len(tuned_beta_records), **macro(tuned_beta_records)}
    beta_comparison = [
        {"strategy": "Fixed beta=0.5", **{key: fixed[key] for key in ("settings", *METRICS)}},
        tuned,
    ]
    payload = {
        "protocol": {
            "candidate_scope": "all_split_scenes",
            "fusion": "raw unless normalization is the experimental variable",
            "alpha": "selected by validation Rsum and frozen for test",
            "beta": 0.5,
        },
        "stability": stability,
        "paired_bootstrap": bootstrap,
        "heatmap_records": heatmap_records,
        "variant_records": variant_records,
        "variant_macro": grouped(variant_records, "variant"),
        "beta_records": beta_records,
        "beta_macro": beta_macro,
        "tuned_beta_records": tuned_beta_records,
        "beta_comparison": beta_comparison,
        "normalization_records": normalization_records,
        "normalization_macro": grouped(normalization_records, "normalization"),
        "alpha_records": alpha_records,
        "alpha_macro": grouped(alpha_records, "alpha"),
    }
    (out / "all_candidate_analyses.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(out / "rq2_rq3_records.csv", variant_records)
    write_csv(out / "beta_records.csv", beta_records)
    write_csv(out / "normalization_records.csv", normalization_records)
    write_csv(out / "alpha_records.csv", alpha_records)
    write_csv(out / "heatmap_delta_rsum.csv", heatmap_records)
    write_heatmap(out / "heatmap_delta_rsum.png", heatmap_records)
    write_heatmap(out / "heatmap_delta_rsum.pdf", heatmap_records)
    write_curve(
        out / "beta_sensitivity.pdf",
        beta_macro,
        "beta",
        "Fixed dual-view weight sensitivity",
        "Target-view weight beta",
    )
    write_curve(
        out / "alpha_sensitivity_macro.pdf",
        payload["alpha_macro"],
        "alpha",
        "Global-local fusion sensitivity",
        "Local evidence weight alpha",
    )

    lines = [
        "# R3Bridge full-candidate core analyses",
        "",
        "Raw fusion over every split scene. Alpha is selected on validation and frozen for test.",
        "",
        "## RQ1 stability",
        "",
        f"- Mean Delta Rsum: {stability['mean_delta_rsum']:+.2f}",
        f"- Median Delta Rsum: {stability['median_delta_rsum']:+.2f}",
        f"- Positive / non-degradation: {100*stability['positive_rate']:.1f}% / {100*stability['non_degradation_rate']:.1f}%",
        (
            "- Stratified paired bootstrap Delta Rsum: "
            f"{bootstrap['macro']['delta']['Rsum']:+.2f} "
            f"[{bootstrap['macro']['ci95']['Rsum'][0]:+.2f}, "
            f"{bootstrap['macro']['ci95']['Rsum'][1]:+.2f}]"
        ),
        "",
    ]
    lines += markdown_table("RQ2/RQ3 global-local and language views", "variant", payload["variant_macro"])
    lines += [""] + markdown_table("Fixed beta sensitivity", "beta", beta_macro)
    lines += [""] + markdown_table("Fixed versus validation-tuned beta", "strategy", beta_comparison)
    lines += [""] + markdown_table("Normalization", "normalization", payload["normalization_macro"])
    lines += [""] + markdown_table("Alpha sensitivity macro", "alpha", payload["alpha_macro"])
    (out / "all_candidate_analyses.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(cells), "output": str(out), "stability": stability}, indent=2))


if __name__ == "__main__":
    main()
