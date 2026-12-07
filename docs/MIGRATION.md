# Independent release migration / 独立整理记录

All implementation changes are confined to this new `ObjBridge/` directory.
The original research tree, its services and its Git/submodule structure are not
reorganized. The subrepository has its own `.git`; no remote is configured and
no remote write has been made. No executable code links back to the parent.

The release copies the original submission preprocessing/parser modules and
research training/export adapters. `SOURCE_MANIFEST.json` records source
revision, source hash, local destination hash, publication inclusion and whether
the copy differs. Original `.git` directories, actual training artifacts, data,
weights and operational queue scripts are excluded.

Main changes in copies:

- New CPU main-table entrypoint using the original float32 evaluator, with strict
  independent gallery validation and machine-readable/csv/LaTeX outputs.
- Full-gallery baseline export and canonical RoMa query alignment.
- Explicit device selection, sequential training plans, output paths confined to
  chosen run roots and historical checkpoint option overrides.
- Portable external paths; no pretrained-model download as an evaluation side
  effect; published cloud links remain explicit placeholders.
- Retained working OneFormer3D export hook with an external upstream-root binding,
  instead of relying on unsupported flags in a pristine upstream CLI.
- Optional sampling-seed manifest to preserve path-derived historical seeds when
  data moves between machines.
- Explicit distinction between historical main-table caches and corrected Nr3D.
- Independent source copies for all seven baselines; four without license files
  remain local/ignored, with fixed-version external fetch commands for clean clones.

## Preparing the public source artifact

From this subrepository, run:

```bash
python -m tools.audit_release
python -m tools.package_source --output outputs/ObjBridge-source.zip
```

The zip uses the default Git publication file set. It excludes `.git`, ignored
local baseline trees, caches, outputs, weights and datasets. Do not replace this
with a zip of the whole working directory. Resource uploading and GitHub pushing
are separate steps and were not performed here.

中文：所有代码修改均位于新子仓库。原仓库和旧旁置 ObjBridge 不作重组，未改服务、未推送远端。来源及副本哈希可审计，源码发布包按 Git 默认文件集生成，不包含未获明确许可的本地第三方副本，也不包含数据、权重或运行输出。
