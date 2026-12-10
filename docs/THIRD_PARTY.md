# Third-party provenance and redistribution / 第三方来源与发布边界

The top-level Apache-2.0 license applies to original ObjBridge release tooling.
It does not replace upstream licenses or apply to data/weights. Source revisions
are in `configs/baseline_sources.json`; imported-file hashes are in
`docs/SOURCE_MANIFEST.json`. Changes in this release concern portable paths,
explicit dispatch, command adapters and input validation; original models remain
under their respective terms.

| Component | Local treatment | Public Git treatment |
|---|---|---|
| ESA | Source copy, MIT retained | Included with license |
| VSE++ | Source copy, MIT retained | Included with license |
| VSE-Infinity | Source copy, MIT retained | Included with license |
| CHAN | Independent source copy | Ignored; pinned external fetch |
| CRCL | Independent adapted source copy | Ignored; pinned external fetch |
| RCL-SGRAF | Independent source copy | Ignored; pinned external fetch |
| RoMa BiGRU/BERT | Independent source copy | Ignored; pinned external fetch |
| OneFormer3D | Modified test/export entrypoint and configs, MIT retained | Overlay included; model code external |
| MMDetection3D | Test entrypoint ancestry | Apache-2.0 notice retained separately |
| OpenShape / Uni3D PointNet2 | External pinned checkouts | Not vendored |

No license file was found in the inspected CHAN/CRCL/RCL/RoMa trees. This is a
record of the inspection, not a claim that the upstream owners prohibit every
use. Until terms are resolved, do not force-add those ignored paths or zip the
entire assembled working directory for public release. Distribute the default
Git file set; the external fetch tool preserves source pinning and applies only
the documented portability edits. `--execute` is required for network fetches.
A public source URL is not itself a redistribution grant.

If the configured fork requires access, provide a permitted mirror or local Git
repository with `python -m tools.fetch_baselines --method METHOD --source METHOD=GIT_SOURCE --execute`.
The downloader checks out the same pinned commit. Use `tools.package_source`
to package a reviewed, committed release tree.

中文：原创工具为 Apache-2.0，第三方代码各自保留许可证。四个缺少许可证文件的基线已经复制成本地独立副本，但默认不进入公开 Git 文件集，干净克隆使用固定版本获取入口。不要使用 `git add -f` 或直接压缩整个工作目录绕过该边界。数据、权重仍遵守各自来源条款；公开下载地址本身不构成再分发授权。
