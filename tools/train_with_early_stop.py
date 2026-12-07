#!/usr/bin/env python3
"""Run a training command and stop after N non-improving validation epochs."""

from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import sys
from pathlib import Path


METRIC_PATTERNS = {
    "R@1": (re.compile(r"\bR@1\b[^0-9-]*(-?\d+(?:\.\d+)?)"),),
    "Rsum": (
        re.compile(r"\bRsum\b[^0-9-]*(-?\d+(?:\.\d+)?)"),
        re.compile(r"\b(?:rsum|best_rsum)\b[^0-9-]*(-?\d+(?:\.\d+)?)", re.IGNORECASE),
    ),
}


def score_from_line(line: str, metric: str) -> float | None:
    is_validation = "Text to scene:" in line or "stage=" in line
    if is_validation:
        for pattern in METRIC_PATTERNS[metric]:
            match = pattern.search(line)
            if match:
                return float(match.group(1))
    if line.lstrip().startswith("{") and '"metrics"' in line and f'"{metric}"' in line:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return None
        metrics = payload.get("metrics") if isinstance(payload, dict) else None
        if isinstance(metrics, dict) and metric in metrics:
            return float(metrics[metric])
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--metric", choices=tuple(METRIC_PATTERNS), default="R@1",
                        help="Validation metric used for checkpoint selection and early stopping.")
    parser.add_argument("--log", required=True)
    parser.add_argument("--state-json", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.command[0] != "--":
        parser.error("training command must follow --")
    args.command = args.command[1:]
    return args


def main() -> None:
    args = parse_args()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_score, stale_epochs, evaluations, stopped_early = float("-inf"), 0, 0, False
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(args.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
            handle.flush()
            score = score_from_line(line, args.metric)
            if score is None:
                continue
            evaluations += 1
            if score > best_score:
                best_score, stale_epochs = score, 0
            else:
                stale_epochs += 1
            if stale_epochs >= args.patience:
                stopped_early = True
                process.send_signal(signal.SIGTERM)
                break
        return_code = process.wait()
    state = {
        "command": args.command,
        "patience": args.patience,
        "evaluations": evaluations,
        "selection_metric": args.metric,
        "best_score": None if best_score == float("-inf") else best_score,
        "stale_epochs": stale_epochs,
        "stopped_early": stopped_early,
        "return_code": return_code,
        "log": str(log_path.resolve()),
    }
    state_path = Path(args.state_json)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    if return_code and not stopped_early:
        raise SystemExit(return_code)


if __name__ == "__main__":
    main()
