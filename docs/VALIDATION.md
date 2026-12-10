# Pipeline validation

Use a fresh checkout and a separate output directory.

1. Install `requirements.txt` and run `python -m unittest discover -s tests -v`.
   The fixtures exercise proposal folder identity, separate Context and Target
   matching, the original precision and tie rules, canonical query coverage,
   full-gallery ranking and rejection of altered cache files.
2. Run `python -m tools.audit_release` and package the chosen commit with
   `python -m tools.package_source --ref <commit>`. The archive is audited
   independently of the working directory.
3. Verify the external archive against its SHA-256, extract it, and run
   `python -m tools.check_assets --resource main-caches --root /path/to/main`.
4. Run the [cached evaluation](REPRODUCTION.md#2-route-a-cached-score-main-table-cpu).
   Check the recorded protocol, manifest SHA-256, 56 configuration identities,
   and completeness flag in the generated JSON. The CSV and LaTeX files are
   generated from the same run.

The CPU route starts from frozen caches. The frozen-weight route requires the
separate CUDA environments and input resources described in [Environments](ENVIRONMENTS.md).
