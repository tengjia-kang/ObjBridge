# Independent release migration / 独立整理记录

The standalone ObjBridge tree contains the code for the 56-setting main
pipeline. Prepared inputs and model dependencies are obtained separately.

The release copies the original submission preprocessing/parser modules and
research training/export adapters. `SOURCE_MANIFEST.json` records source
revision, source hash, local destination hash, publication inclusion and whether
the copy differs. Original `.git` directories, actual training artifacts, data,
weights and operational queue scripts are excluded.

Main changes in copies:

- CPU main evaluation with explicit mixed-precision fusion, manifest checks,
  independent query and gallery validation, and local JSON, CSV and LaTeX outputs.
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

The ZIP is generated from the committed tree at HEAD. Use `--ref` to select
another release commit. The packaging command audits the archived snapshot
before writing the ZIP.

中文：所有代码修改均位于新子仓库。原仓库和旧旁置 ObjBridge 不作重组，未改服务、未推送远端。来源及副本哈希可审计，源码发布包按 Git 默认文件集生成，不包含未获明确许可的本地第三方副本，也不包含数据、权重或运行输出。
