# External models

Uni3D, OpenShape, ULIP (for ULIP-2), and OneFormer3D are pinned official Git submodules.
Initialize with `git submodule update --init --recursive`. Do not use `--remote` for
reproduction: it changes the selected versions. PointNet2 CUDA source is under
`Uni3D/dependencies/Pointnet2_PyTorch/pointnet2_ops_lib`. Model weights are separate.

The original parent project also contained author forks with rewritten/local history.
Their commits were not available from the official repositories. The current pins
identify the official code used in this standalone release; cached historical results
remain separate and do not imply bit-exact fresh feature extraction from these pins.
