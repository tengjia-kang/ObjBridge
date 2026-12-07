from __future__ import annotations

import argparse
import os
import os.path as osp
import subprocess
import sys
from typing import List, Optional


def _test_py(oneformer3d_root: str) -> str:
    return osp.join(osp.dirname(__file__), "..", "third_party", "oneformer3d_overlay", "tools", "test.py")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--oneformer3d-root",
        required=True,
        help="Path to an external OneFormer3D checkout; it is not bundled here.",
    )
    p.add_argument("--task", default="lidar_seg", choices=["mono_det", "multi-view_det", "lidar_det", "lidar_seg", "multi-modality_det"])
    p.add_argument("--work-dir", default=None)
    p.add_argument("--export-dir", required=True)
    p.add_argument("--export-limit", type=int, default=0)
    p.add_argument("--export-inst-score-thr", type=float, default=0.8)
    p.add_argument("--export-min-points", type=int, default=200)
    p.add_argument("--export-max-insts", type=int, default=200)
    p.add_argument("--export-merge", action="store_true")
    p.add_argument("--launcher", default="none", choices=["none", "pytorch", "slurm", "mpi"])
    p.add_argument("--gpu", type=str, default=None)
    p.add_argument("--cfg-options", nargs="+", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def _to_cmd(args) -> List[str]:
    cmd = [
        sys.executable,
        _test_py(args.oneformer3d_root),
        args.config,
        args.checkpoint,
        "--task",
        args.task,
        "--launcher",
        args.launcher,
        "--export-instances",
        "--export-dir",
        args.export_dir,
        "--export-limit",
        str(int(args.export_limit)),
        "--export-min-points",
        str(int(args.export_min_points)),
    ]
    if args.work_dir is not None:
        cmd.extend(["--work-dir", args.work_dir])
    if args.export_inst_score_thr is not None:
        cmd.extend(["--export-inst-score-thr", str(float(args.export_inst_score_thr))])
    if args.export_max_insts is not None:
        cmd.extend(["--export-max-insts", str(int(args.export_max_insts))])
    if args.export_merge:
        cmd.append("--export-merge")
    if args.cfg_options:
        cmd.append("--cfg-options")
        cmd.extend(args.cfg_options)
    return cmd


def main():
    args = build_parser().parse_args()

    test_py = _test_py(args.oneformer3d_root)
    if not osp.exists(test_py):
        raise FileNotFoundError(test_py)
    if not osp.exists(args.config):
        raise FileNotFoundError(args.config)
    if not osp.exists(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)
    # Config base paths must be prepared explicitly; never mutate an external checkout.

    cmd = _to_cmd(args)
    env = os.environ.copy()
    env["ONEFORMER3D_ROOT"] = osp.abspath(args.oneformer3d_root)
    if args.gpu is not None and args.gpu != "":
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.dry_run:
        print(" ".join(cmd))
        return

    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
