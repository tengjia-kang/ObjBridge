# Local artifact bundle

The Level-1 artifact bundle is intentionally stored outside the Git repository.
Set `OBJBRIDGE_ARTIFACTS` to its directory before running the reproduction
script. The bundle contains score caches and manifests, not raw benchmark data,
third-party model weights, or training checkpoints.
