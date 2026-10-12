#!/usr/bin/env python3
"""Write a compact anonymous LaTeX summary from reproduced main results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    macro = payload["macro"]
    lines = [
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Method & R@1 & R@5 & R@10 & Rsum & MRR\\", r"\midrule",
    ]
    for name, value in (("Global Retrieval", macro["coarse"]), (r"ObjBridge", macro["objbridge"])):
        lines.append(
            f"{name} & {value['R@1']:.2f} & {value['R@5']:.2f} & {value['R@10']:.2f} & {value['Rsum']:.2f} & {value['MRR']:.4f}\\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
