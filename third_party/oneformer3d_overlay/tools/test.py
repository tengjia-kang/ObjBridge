# Adapted MMDetection3D test entrypoint with the research ExportInstancesHook.
# Modified for ObjBridge: external upstream root supplied by environment.
import argparse
import os
import os.path as osp
import sys

import numpy as np

_REPO_ROOT = os.environ['ONEFORMER3D_ROOT']
if osp.isdir(_REPO_ROOT) and _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_MMDET3D_DIR = osp.join(_REPO_ROOT, 'mmdetection3d')
if osp.isdir(_MMDET3D_DIR) and _MMDET3D_DIR not in sys.path:
    sys.path.insert(0, _MMDET3D_DIR)

try:
    import torch
    _orig_torch_load = torch.load

    def _torch_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _orig_torch_load(*args, **kwargs)

    torch.load = _torch_load
except Exception:
    pass

from mmengine.config import Config, ConfigDict, DictAction
from mmengine.hooks import Hook
from mmengine.registry import RUNNERS
from mmengine.runner import Runner

from mmdet3d.utils import replace_ceph_backend


# TODO: support fuse_conv_bn and format_only
def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet3D test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--work-dir',
        help='the directory to save the file containing evaluation metrics')
    parser.add_argument(
        '--ceph', action='store_true', help='Use ceph as data storage backend')
    parser.add_argument(
        '--show', action='store_true', help='show prediction results')
    parser.add_argument(
        '--show-dir',
        help='directory where painted images will be saved. '
        'If specified, it will be automatically saved '
        'to the work_dir/timestamp/show_dir')
    parser.add_argument(
        '--score-thr', type=float, default=0.1, help='bbox score threshold')
    parser.add_argument(
        '--task',
        type=str,
        choices=[
            'mono_det', 'multi-view_det', 'lidar_det', 'lidar_seg',
            'multi-modality_det'
        ],
        help='Determine the visualization method depending on the task.')
    parser.add_argument(
        '--wait-time', type=float, default=2, help='the interval of show (s)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument(
        '--tta', action='store_true', help='Test time augmentation')
    parser.add_argument(
        '--export-instances',
        action='store_true',
        help='Export predicted instances to external files.')
    parser.add_argument(
        '--export-dir',
        type=str,
        default=None,
        help='Directory to save exported instances. Defaults to '
        '<work_dir>/export_instances.')
    parser.add_argument(
        '--export-inst-score-thr',
        type=float,
        default=None,
        help='Only export instances with score >= this value.')
    parser.add_argument(
        '--export-min-points',
        type=int,
        default=100,
        help='Only export instances with at least this many points.')
    parser.add_argument(
        '--export-max-insts',
        type=int,
        default=None,
        help='Export at most this many instances per sample (by score).')
    parser.add_argument(
        '--export-merge',
        action='store_true',
        help='Also export a merged point cloud with per-point instance id.')
    parser.add_argument(
        '--export-limit',
        type=int,
        default=-1,
        help='Only export the first N samples. Set to 0 to export all.')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/test.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def trigger_visualization_hook(cfg, args):
    default_hooks = cfg.default_hooks
    if 'visualization' in default_hooks:
        visualization_hook = default_hooks['visualization']
        # Turn on visualization
        visualization_hook['draw'] = True
        if args.show:
            visualization_hook['show'] = True
            visualization_hook['wait_time'] = args.wait_time
        if args.show_dir:
            visualization_hook['test_out_dir'] = args.show_dir
        all_task_choices = [
            'mono_det', 'multi-view_det', 'lidar_det', 'lidar_seg',
            'multi-modality_det'
        ]
        assert args.task in all_task_choices, 'You must set '\
            f"'--task' in {all_task_choices} in the command " \
            'if you want to use visualization hook'
        visualization_hook['vis_task'] = args.task
        visualization_hook['score_thr'] = args.score_thr
    else:
        raise RuntimeError(
            'VisualizationHook must be included in default_hooks.'
            'refer to usage '
            '"visualization=dict(type=\'VisualizationHook\')"')

    return cfg


def _as_numpy(x):
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    try:
        import torch
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def _normalize_rgb(rgb):
    if rgb is None:
        return None
    rgb = rgb.astype(np.float32, copy=False)
    mx = float(np.nanmax(rgb)) if rgb.size else 0.0
    mn = float(np.nanmin(rgb)) if rgb.size else 0.0
    if -2.0 <= mn and mx <= 2.0:
        rgb = rgb * 127.5 + 127.5
    elif 0.0 <= mn and mx <= 1.0:
        rgb = rgb * 255.0
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return rgb


def _write_ply_xyzrgb(file_path, xyz, rgb=None, extra_int=None):
    os.makedirs(osp.dirname(file_path), exist_ok=True)
    n = int(xyz.shape[0])
    has_rgb = rgb is not None
    has_extra = extra_int is not None
    with open(file_path, 'w') as f:
        f.write('ply\n')
        f.write('format ascii 1.0\n')
        f.write(f'element vertex {n}\n')
        f.write('property float x\n')
        f.write('property float y\n')
        f.write('property float z\n')
        if has_rgb:
            f.write('property uchar red\n')
            f.write('property uchar green\n')
            f.write('property uchar blue\n')
        if has_extra:
            f.write('property int instance_id\n')
        f.write('end_header\n')

        if has_rgb and has_extra:
            data = np.empty((n, 7), dtype=object)
            data[:, 0:3] = xyz.astype(np.float32, copy=False)
            data[:, 3:6] = rgb.astype(np.uint8, copy=False)
            data[:, 6] = extra_int.astype(np.int32, copy=False)
            np.savetxt(f, data, fmt='%.6f %.6f %.6f %d %d %d %d')
        elif has_rgb:
            data = np.empty((n, 6), dtype=object)
            data[:, 0:3] = xyz.astype(np.float32, copy=False)
            data[:, 3:6] = rgb.astype(np.uint8, copy=False)
            np.savetxt(f, data, fmt='%.6f %.6f %.6f %d %d %d')
        elif has_extra:
            data = np.empty((n, 4), dtype=object)
            data[:, 0:3] = xyz.astype(np.float32, copy=False)
            data[:, 3] = extra_int.astype(np.int32, copy=False)
            np.savetxt(f, data, fmt='%.6f %.6f %.6f %d')
        else:
            np.savetxt(f, xyz, fmt='%.6f %.6f %.6f')


class ExportInstancesHook(Hook):
    def __init__(self, export_dir, inst_class_names=None, score_thr=None, min_points=100, max_insts=None, export_merge=False, export_limit=1):
        self.export_dir = export_dir
        self.inst_class_names = inst_class_names
        self.score_thr = score_thr
        self.min_points = int(min_points)
        self.max_insts = max_insts
        self.export_merge = export_merge
        self.export_limit = int(export_limit)
        self._exported = 0

    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.export_limit > 0 and self._exported >= self.export_limit:
            return
        if not outputs:
            return
        if isinstance(outputs, dict):
            outputs = [outputs]

        points = None
        if isinstance(data_batch, dict):
            inputs = data_batch.get('inputs', data_batch)
            if isinstance(inputs, dict):
                points = inputs.get('points', None)
        if isinstance(points, (list, tuple)):
            points = points[0] if points else None
        points = _as_numpy(points)
        if points is None:
            return

        xyz_all = points[:, :3].astype(np.float32, copy=False)
        rgb_all = _normalize_rgb(points[:, 3:6]) if points.shape[1] >= 6 else None
        n_points = xyz_all.shape[0]

        for out in outputs:
            data_sample = out
            if hasattr(out, 'data_samples'):
                data_sample = out.data_samples
            if isinstance(data_sample, (list, tuple)):
                data_sample = data_sample[0] if data_sample else None
            if data_sample is None or not hasattr(data_sample, 'pred_pts_seg'):
                continue

            meta = getattr(data_sample, 'metainfo', {}) or {}
            lidar_path = meta.get('lidar_path', None)
            sample_idx = meta.get('sample_idx', None)
            scene_id = None
            if isinstance(sample_idx, str):
                scene_id = sample_idx
            elif isinstance(lidar_path, str):
                scene_id = osp.splitext(osp.basename(lidar_path))[0]
            elif sample_idx is not None:
                scene_id = str(sample_idx)
            else:
                scene_id = f'sample_{batch_idx:06d}'

            pred = data_sample.pred_pts_seg
            masks = getattr(pred, 'pts_instance_mask', None)
            if isinstance(masks, (list, tuple)):
                masks = masks[0]
            masks = _as_numpy(masks)
            if masks is None:
                continue

            if masks.ndim != 2:
                continue
            if masks.shape[0] == n_points and masks.shape[1] != n_points:
                masks = masks.T
            if masks.shape[1] != n_points:
                continue

            inst_labels = _as_numpy(getattr(pred, 'instance_labels', None))
            inst_scores = _as_numpy(getattr(pred, 'instance_scores', None))
            if inst_scores is None:
                inst_scores = np.ones((masks.shape[0],), dtype=np.float32)
            if inst_labels is None:
                inst_labels = np.full((masks.shape[0],), -1, dtype=np.int64)

            n_inst = masks.shape[0]
            inst_scores = inst_scores.reshape(-1)[:n_inst]
            inst_labels = inst_labels.reshape(-1)[:n_inst]

            order = np.argsort(-inst_scores)
            if self.max_insts is not None:
                order = order[:int(self.max_insts)]

            scene_dir = osp.join(self.export_dir, scene_id)
            os.makedirs(scene_dir, exist_ok=True)

            if self.export_merge:
                merged_id = np.full((n_points,), -1, dtype=np.int32)
                for rank, k in enumerate(order):
                    if self.score_thr is not None and float(inst_scores[k]) < float(self.score_thr):
                        continue
                    m = masks[k].astype(bool, copy=False)
                    if int(m.sum()) < self.min_points:
                        continue
                    m = np.logical_and(m, merged_id < 0)
                    merged_id[m] = int(rank)
                _write_ply_xyzrgb(osp.join(scene_dir, 'instances_merged.ply'), xyz_all, rgb_all, extra_int=merged_id)

            for rank, k in enumerate(order):
                score = float(inst_scores[k])
                if self.score_thr is not None and score < float(self.score_thr):
                    continue
                m = masks[k].astype(bool, copy=False)
                if int(m.sum()) < self.min_points:
                    continue
                label = int(inst_labels[k])
                label_name = None
                if self.inst_class_names is not None and 0 <= label < len(self.inst_class_names):
                    label_name = self.inst_class_names[label]
                if label_name:
                    fname = f'inst_{rank:04d}_label_{label_name}_score_{score:.4f}.ply'
                else:
                    fname = f'inst_{rank:04d}_label_{label}_score_{score:.4f}.ply'
                xyz = xyz_all[m]
                rgb = rgb_all[m] if rgb_all is not None else None
                _write_ply_xyzrgb(osp.join(scene_dir, fname), xyz, rgb)
            self._exported += 1


def main():
    args = parse_args()

    # load config
    cfg = Config.fromfile(args.config)

    # TODO: We will unify the ceph support approach with other OpenMMLab repos
    if args.ceph:
        cfg = replace_ceph_backend(cfg)

    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    cfg.load_from = args.checkpoint

    if args.show or args.show_dir:
        cfg = trigger_visualization_hook(cfg, args)

    if args.tta:
        # Currently, we only support tta for 3D segmentation
        # TODO: Support tta for 3D detection
        assert 'tta_model' in cfg, 'Cannot find ``tta_model`` in config.'
        assert 'tta_pipeline' in cfg, 'Cannot find ``tta_pipeline`` in config.'
        cfg.test_dataloader.dataset.pipeline = cfg.tta_pipeline
        cfg.model = ConfigDict(**cfg.tta_model, module=cfg.model)

    # build the runner from config
    if 'runner_type' not in cfg:
        # build the default runner
        runner = Runner.from_cfg(cfg)
    else:
        # build customized runner from the registry
        # if 'runner_type' is set in the cfg
        runner = RUNNERS.build(cfg)

    if args.export_instances:
        export_dir = args.export_dir
        if export_dir is None:
            export_dir = osp.join(cfg.work_dir, 'export_instances')
        inst_class_names = None
        if 'class_names' in cfg and isinstance(cfg.class_names, list):
            inst_class_names = cfg.class_names[2:2 + cfg.model.get('num_classes', 0)]
        runner.register_hook(
            ExportInstancesHook(
                export_dir=export_dir,
                inst_class_names=inst_class_names,
                score_thr=args.export_inst_score_thr,
                min_points=args.export_min_points,
                max_insts=args.export_max_insts,
                export_merge=args.export_merge,
                export_limit=args.export_limit),
            priority='LOW')

    # start testing
    runner.test()


if __name__ == '__main__':
    main()
