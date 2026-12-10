"""Check a tracked source tree or an exported release snapshot on CPU."""

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Audit a source snapshot instead of tracked paths")
    args = parser.parse_args()
    root = args.snapshot or ROOT
    if args.snapshot:
        paths = sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink())
    else:
        names = subprocess.check_output(["git", "ls-files", "--cached", "-z"], cwd=root)
        paths = [root / name for name in sorted(set(names.decode().split("\0")) - {""})]

    errors = []
    python_count = shell_count = 0
    for path in paths:
        relative = path.relative_to(root)
        if relative.parts[0] in {"research", "ablations", "outputs"} or "ablations" in relative.parts:
            errors.append(f"out-of-scope path: {relative}")
        if path.is_symlink():
            errors.append(f"symlink: {relative}")
            continue
        if not path.is_file():
            errors.append(f"missing tracked file: {relative}")
            continue
        if path.stat().st_size > 2 * 1024 * 1024:
            errors.append(f"large file: {relative}")
        if path.suffix in {".pt", ".pth", ".npy", ".npz", ".bin", ".safetensors"}:
            errors.append(f"payload: {relative}")
        if path.suffix == ".py":
            try:
                ast.parse(path.read_text())
                python_count += 1
            except SyntaxError as error:
                errors.append(f"{relative}: {error}")
        if path.suffix == ".sh":
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            shell_count += 1
            if result.returncode:
                errors.append(f"{relative}: {result.stderr}")
        if path.suffix in {".py", ".sh", ".json", ".md"}:
            content = path.read_text()
            if re.search(r"/home/[A-Za-z0-9_-]+/|/mnt/(disk_sd[a-z]|newdisk|zhitai2T)/[A-Za-z0-9_-]+/", content):
                errors.append(f"machine path: {relative}")
            if re.search(r"-----BEGIN (RSA |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}", content):
                errors.append(f"credential pattern: {relative}")
    cells = json.loads((root / "configs/training_matrix.json").read_text())["cells"]
    identities = {(r["dataset"], r["method"], r["encoder"]) for r in cells}
    if len(cells) != 56 or len(identities) != 56:
        errors.append("matrix is not 56 unique cells")
    print(json.dumps({
        "public_files": len(paths),
        "python_syntax_checks": python_count,
        "shell_syntax_checks": shell_count,
        "matrix_cells": len(cells),
        "errors": errors,
    }, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
