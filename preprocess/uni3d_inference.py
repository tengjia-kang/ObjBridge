"""Uni3D-G inference adapter; upstream source remains an unmodified submodule."""
from pathlib import Path
from types import SimpleNamespace
import sys
from ulip_inference import sha256, l2_normalize, sample_xyzrgb

EMBED_DIM = 1024

def load_uni3d(*, uni3d_root: Path, checkpoint: Path, cache_root: Path, device: str, precision='fp32'):
    import torch
    root=uni3d_root.resolve()
    if not (root/'models/uni3d.py').is_file():raise FileNotFoundError(root)
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    ops=root/'dependencies/Pointnet2_PyTorch/pointnet2_ops_lib'
    sys.path[:0]=[str(root),str(ops)]
    from ulip_inference import install_torch_compatibility_shim
    install_torch_compatibility_shim()
    from models.uni3d import create_uni3d
    args=SimpleNamespace(pc_model='eva_giant_patch14_560',pretrained_pc='',pc_feat_dim=1408,
        embed_dim=EMBED_DIM,pc_encoder_dim=512,group_size=64,num_group=512,
        drop_path_rate=0.,patch_dropout=0.)
    model=create_uni3d(args)
    payload=torch.load(checkpoint,map_location='cpu')
    state=payload.get('module',payload.get('state_dict',payload))
    state={key.removeprefix('module.'):value for key,value in state.items()}
    # A mismatch must fail; random or incomplete point weights are not evidence.
    model.load_state_dict(state,strict=True)
    if precision=='fp16':model=model.half()
    elif precision!='fp32':raise ValueError(precision)
    model=model.to(device).eval()
    return model,torch.device(device),dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
        model='Uni3D-G',embedding_dim=EMBED_DIM,precision=precision,
        text_model='EVA02-E-14-plus; must match the paired pretrained text checkpoint')
