from pathlib import Path
import sys
import os

# _file_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # for .py script
# sys.path.append(_file_path)

import laspy
import numpy as np
import torch
from src import transforms
from src.data import Data
from src.utils import init_config
from src.datasets.dm_rail_config import *
from src.transforms import instantiate_datamodule_transforms
from src.utils.color import to_float_rgb
import hydra

def read_local_tile(
        filepath, 
        xyz=True, 
        rgb=False, 
        intensity=True, 
        semantic=True, 
        instance=False,
        remap=True, 
        max_intensity=65535):
    """
        Read a Vancouver tile saved as LAS.

        :param filepath: str
            Absolute path to the LAS file
        :param xyz: bool
            Whether XYZ coordinates should be saved in the output Data.pos
        :param rgb: bool
            Whether RGB colors should be saved in the output Data.rgb
        :param intensity: bool
            Whether intensity should be saved in the output Data.rgb
        :param semantic: bool
            Whether semantic labels should be saved in the output Data.y
        :param instance: bool
            Whether instance labels should be saved in the output Data.obj
        :param remap: bool
            Whether semantic labels should be mapped from their Vancouver ID
            to their train ID
        :param max_intensity: float
            Maximum value used to clip intensity signal before normalizing 
            to [0, 1]
    """
    # Create an emty Data object
    data = Data()
    las = laspy.read(filepath)
    # las.x -= las.x.min()
    # las.y -= las.y.min()
    # las.z -= las.z.min()

    # Populate data with point coordinates 
    if xyz:
        # Apply the scale provided by the LAS header
        pos = torch.stack([
            torch.tensor(las[axis])
            for axis in ["x", "y", "z"]], dim=-1)
        # pos *= las.header.scale
        # pos_offset = pos[0]
        pos_offset = torch.tensor([pos[:,0].min().item(),
                                pos[:,1].min().item(), 
                                pos[:,2].min().item()])
        data.pos = (pos - pos_offset).float()
        data.pos_offset = pos_offset
        # data.pos_offset = torch.tensor([las.x.min(), las.y.min(), las.z.min()])

    # Populate data with point RGB colors
    if rgb:
        # RGB stored in uint16 lives in [0, 65535]
        data.rgb = to_float_rgb(torch.stack([
            torch.FloatTensor(las[axis].astype('float32') / 65535)
            for axis in ["red", "green", "blue"]], dim=-1))

    # Populate data with point LiDAR intensity
    if intensity:
        # Heuristic to bring the intensity distribution in [0, 1]
        data.intensity = torch.FloatTensor(
            las['intensity'].astype('float32')
        ).clip(min=0, max=max_intensity) / max_intensity

    # Populate data with point semantic segmentation labels
    if semantic:
        y = torch.LongTensor(las['classification'])
        data.y = torch.from_numpy(ID2TRAINID)[y] if remap else y

    # Populate data with point panoptic segmentation labels
    if instance:
        raise NotImplementedError("The dataset does not contain instance labels.")

    return data, las


def _build_trainid2id():
    """Build a reverse mapping from train IDs back to original LAS
    classification IDs. Uses the first original ID found for each
    train ID.
    """
    trainid2id = {}
    for original_id, train_id in enumerate(ID2TRAINID):
        if train_id not in trainid2id:
            trainid2id[train_id] = original_id
    max_train_id = max(trainid2id.keys())
    return np.array([trainid2id.get(i, 0) for i in range(max_train_id + 1)])


TRAINID2ID = _build_trainid2id()


EXTRA_DIMS = ['linearity', 'verticality', 'planarity', 'scattering', 'elevation']


def write_results_to_laz(
        las,
        nag,
        nag_level=0,
        raw_semseg_y=None,
        output_path=None,
        remap=True,
        max_intensity=65535,
        extra_dims=None):
  
    if extra_dims is None:
        extra_dims = EXTRA_DIMS

    data = nag[nag_level]

    if raw_semseg_y is not None:
        labels = raw_semseg_y.cpu().numpy() #.astype(np.uint8)
        if remap:
            labels = TRAINID2ID[labels]
        las.classification = labels.astype(np.uint8)

    for name in extra_dims:
        attr = getattr(data, name, None)
        if attr is None:
            print(f"Extra dimension {name} not found in data")
            continue
        values = attr.cpu().numpy().squeeze()
        las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=np.float32))
        las[name] = values.astype(np.float32)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path = output_path.with_suffix('with_results.laz')
    las.write(str(output_path))
    print(f"Wrote {las.header.point_count} points to {output_path}")


def create_model(cfg, ckpt_path):
    model = hydra.utils.instantiate(cfg.model)
    model = model._load_from_checkpoint(ckpt_path)
    model.eval()
    return model

def compute_raw_to_voxel_index(raw_pos, voxel_pos, grid_size):
    """Recompute the raw→voxel mapping on CPU by quantizing both raw
    and voxel positions to the same grid used by GridSampling3D, then
    matching by grid cell hash.

    This bypasses the corrupted sub Cluster from GPU-chunked
    GridSampling3D.
    """
    raw_q = torch.div(raw_pos, grid_size, rounding_mode='floor').long()
    vox_q = torch.div(voxel_pos, grid_size, rounding_mode='floor').long()

    offset = torch.min(raw_q.min(dim=0).values, vox_q.min(dim=0).values)
    raw_q = raw_q - offset
    vox_q = vox_q - offset
    max_vals = torch.max(raw_q.max(dim=0).values, vox_q.max(dim=0).values) + 1

    mult = torch.tensor(
        [max_vals[1] * max_vals[2], max_vals[2], 1], dtype=torch.long)
    raw_hash = (raw_q * mult).sum(dim=1)
    vox_hash = (vox_q * mult).sum(dim=1)

    sorted_vox_hash, vox_sort_idx = vox_hash.sort()
    raw_in_sorted = torch.searchsorted(sorted_vox_hash, raw_hash)
    clamped = raw_in_sorted.clamp(max=vox_sort_idx.shape[0] - 1)
    n_unmatched = (sorted_vox_hash[clamped] != raw_hash).sum().item()
    if n_unmatched > 0:
        print(f"WARNING: {n_unmatched} raw points had no exact voxel hash match "
              f"(likely float32 grid-boundary precision); assigned to nearest voxel.")
    raw_to_voxel = vox_sort_idx[clamped]

    return raw_to_voxel


def process_local_tile(filepath, output_path=None, ckpt_path=None):
    cfg = init_config("train.yaml", overrides=["experiment=semantic/kitti360"])
    transforms_dict = instantiate_datamodule_transforms(cfg.datamodule)
    print("loaded transforms_dict")

    local_data, las = read_local_tile(filepath=filepath)
    raw_pos = local_data.pos.clone()
    print(f"raw points: {raw_pos.shape[0]}")

    nag = transforms_dict['pre_transform'](local_data)
    print("pre_transform done")

    voxel_pos = nag[0].pos.cpu().float()
    super_idx_l0_to_l1 = nag[0].super_index.cpu().clone()
    grid_size = cfg.datamodule.voxel

    print(f"recomputing raw→voxel mapping on CPU (grid_size={grid_size})...")
    raw_to_voxel = compute_raw_to_voxel_index(raw_pos, voxel_pos, grid_size)
    print(f"raw→voxel: shape={raw_to_voxel.shape}, "
          f"range=[{raw_to_voxel.min()}, {raw_to_voxel.max()}], "
          f"num_voxels={voxel_pos.shape[0]}")

    nag = nag.cuda()

    if 'on_device_test_transform' in transforms_dict:
        nag = transforms_dict['on_device_test_transform'](nag)
        print("on_device_test_transform done")

    model = create_model(cfg, ckpt_path)
    with torch.no_grad():
        output = model(nag)
        print("inference done")

    torch.cuda.synchronize()
    pred = output.semantic_pred().cpu()
    voxel_pred = pred[super_idx_l0_to_l1]
    raw_semseg_y = voxel_pred[raw_to_voxel]
    print(f"full_res_semantic_pred done, shape={raw_semseg_y.shape}")

    write_results_to_laz(las, nag, 0, raw_semseg_y, output_path)
    print(f"wrote results to {output_path}")

def main(filepath, output_path=None, ckpt_path=None):
    print(f"processing {filepath} to {output_path}")
    process_local_tile(filepath, output_path, ckpt_path)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--filepath", type=str, required=True)
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output LAZ file path (default: <input>_processed.laz)")
    parser.add_argument("-c", "--ckpt", type=str, default=None,
                        help="Checkpoint file path")
    args = parser.parse_args()

    if args.ckpt is None:
        args.ckpt = "/home/dmadmin/workspace/superpoint_transformer/logs/train/runs/2026-03-27_13-44-37/checkpoints/last.ckpt"

    main(args.filepath, args.output, args.ckpt)