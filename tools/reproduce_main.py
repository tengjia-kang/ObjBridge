"""Evaluate selected cells of the versioned ObjBridge main matrix on CPU."""

import argparse
import csv
import json
from pathlib import Path

from objbridge.cache_manifest import (
    checked_path, gallery_path, queries_path, read_manifest, read_split, required_paths,
    score_path, sha256_file,
)
from objbridge.core import (
    DATASETS, ENCODERS, METHODS, METRICS, SPLITS, VIEWS, evaluate, load_validated,
    select_alpha, select_cells,
)


def write_results(output, result):
    output.mkdir(parents=True, exist_ok=True)
    (output / "main_results.json").write_text(json.dumps(result, indent=2) + "\n")
    rows = [
        {
            **{key: record[key] for key in ("dataset", "method", "encoder", "alpha")},
            "system": system,
            **record[system],
        }
        for record in result["records"]
        for system in ("global", "objbridge")
    ]
    with (output / "main_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    line_end = " " + chr(92) * 2
    lines = [
        "% Generated from supplied caches.",
        r"\begin{tabular}{llllrrrrr}",
        "Dataset & Method & Encoder & System & R@1 & R@5 & R@10 & Rsum & MRR" + line_end,
    ]
    for row in rows:
        labels = [row[key].replace("_", r"\_") for key in ("dataset", "method", "encoder", "system")]
        lines.append(" & ".join(labels + [f"{row[key]:.4f}" for key in METRICS]) + line_end)
    lines.append(r"\end{tabular}")
    (output / "table_main.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Defaults to manifest.json in the cache root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--encoder", choices=ENCODERS)
    args = parser.parse_args()

    manifest = args.manifest or args.cache_root / "manifest.json"
    protocol, hashes = read_manifest(manifest)
    manifest_sha256 = sha256_file(manifest)
    cells = select_cells(args.dataset, args.method, args.encoder)
    missing = set(required_paths(cells)) - hashes.keys()
    if missing:
        raise ValueError(f"manifest is missing {len(missing)} required inputs: {sorted(missing)[:4]}")

    split_inputs = {}
    for dataset in dict.fromkeys(cell[0] for cell in cells):
        for split in SPLITS:
            split_inputs[dataset, split] = read_split(args.cache_root, dataset, split, hashes)
        if set(split_inputs[dataset, "val"][0]).intersection(split_inputs[dataset, "test"][0]):
            raise ValueError(f"{dataset}: validation and test galleries overlap")

    records = []
    for dataset, method, encoder in cells:
        arrays, input_names = {}, []
        for split in SPLITS:
            gallery, queries = split_inputs[dataset, split]
            names = [score_path(dataset, method, encoder, split, view) for view in VIEWS]
            arrays[split] = load_validated(
                *(checked_path(args.cache_root, name) for name in names),
                gallery, queries, hashes=tuple(hashes[name] for name in names),
            )
            input_names.extend([gallery_path(dataset, split), queries_path(dataset, split), *names])

        alpha, validation = select_alpha(arrays["val"])
        records.append({
            "dataset": dataset, "method": method, "encoder": encoder, "alpha": alpha,
            "validation": validation,
            "global": evaluate(arrays["test"], 0),
            "objbridge": evaluate(arrays["test"], alpha),
            "input_sha256": {name: hashes[name] for name in input_names},
        })

    macro = {
        system: {key: sum(r[system][key] for r in records) / len(records) for key in METRICS}
        for system in ("global", "objbridge")
    }
    result = {
        "protocol": protocol,
        "scoring": "full-gallery-raw-beta0.5-mixed-precision",
        "manifest_sha256": manifest_sha256,
        "settings": len(records),
        "complete_main_matrix": cells == select_cells(),
        "macro": macro,
        "records": records,
    }
    write_results(args.output, result)
    print(json.dumps({
        "protocol": protocol, "settings": len(records),
        "complete_main_matrix": result["complete_main_matrix"], "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
