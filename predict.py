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
        print(f"pos shape: {data.pos.shape}")

    # Populate data with point RGB colors
    if rgb:
        # RGB stored in uint16 lives in [0, 65535]
        data.rgb = to_float_rgb(torch.stack([
            torch.FloatTensor(las[axis].astype('float32') / 65535)
            for axis in ["red", "green", "blue"]], dim=-1))
        print(f"rgb shape: {data.rgb.shape}")
    # Populate data with point LiDAR intensity
    if intensity:
        # Heuristic to bring the intensity distribution in [0, 1]
        data.intensity = torch.FloatTensor(
            las['intensity'].astype('float32')
        ).clip(min=0, max=max_intensity) / max_intensity
        print(f"intensity shape: {data.intensity.shape}")
    # Populate data with point semantic segmentation labels
    if semantic:
        y = torch.LongTensor(las['classification'])
        data.y = torch.from_numpy(ID2TRAINID)[y] if remap else y
        print(f"y shape: {data.y.shape}")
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

    if raw_semseg_y is not None:
        labels = raw_semseg_y.cpu().numpy() #.astype(np.uint8)
        if remap:
            labels = TRAINID2ID[labels]
        las.classification = labels.astype(np.uint8)
    
    data = nag[nag_level]
    # super_index_level0_to_level1 = data.super_index
    super_index_raw_to_level0 = data.sub.to_super_index()

    for name in extra_dims:
        if data[name] is None:
            print(f"Extra dimension {name} not found in data")
            continue
        attr = data[name][super_index_raw_to_level0]
        values = attr.cpu().numpy().squeeze().astype(np.float64)

        # Quantize to a scaled uint16 extra dimension instead of float32.
        # The geometric features have a small dynamic range, so this is
        # near-lossless yet halves the per-point width (4->2 bytes) and,
        # crucially, removes the high-entropy float mantissa that makes
        # LAZ compression of raw floats ineffective.
        vmin = float(values.min())
        vmax = float(values.max())
        scale = max((vmax - vmin) / 65535.0, 1e-9)
        las.add_extra_dim(laspy.ExtraBytesParams(
            name=name,
            type=np.uint16,
            scales=np.array([scale]),
            offsets=np.array([vmin])))
        print(f"{name} before shape: {data[name].shape}, after shape: {values.shape} "
              f"(range [{vmin:.4f}, {vmax:.4f}], scale {scale:.2e})")
        las[name] = values

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # output_path = output_path.with_suffix('with_results.laz')
        if output_path.suffix.lower() != ".laz":
            print(f"WARNING: output '{output_path.name}' is not '.laz' -- "
                  f"it will be written UNCOMPRESSED. Use a .laz extension to "
                  f"enable LAZ compression.")
    las.write(str(output_path))
    print(f"Wrote {las.header.point_count} points to {output_path}")


def create_model(cfg, ckpt_path):
    model = hydra.utils.instantiate(cfg.model)
    model = model._load_from_checkpoint(ckpt_path)
    model.eval()
    return model

def process_local_tile(filepath, output_path=None, ckpt_path=None):
    cfg = init_config("train.yaml", overrides=["experiment=semantic/dm_rails"])
    transforms_dict = instantiate_datamodule_transforms(cfg.datamodule)
    print("loaded transforms_dict")

    local_data, las = read_local_tile(filepath=filepath)
    nag = transforms_dict['pre_transform'](local_data)
    nag = nag.cuda()
    print("pre_transform done")

    if 'on_device_test_transform' in transforms_dict:
        nag = nag.cuda()
        nag = transforms_dict['on_device_test_transform'](nag)
        print("on_device_test_transform done")

    model = create_model(cfg, ckpt_path)
    with torch.no_grad():
        output = model(nag)
        print("inference done")

    raw_semseg_y = output.full_res_semantic_pred(
        super_index_level0_to_level1=nag[0].super_index,
        sub_level0_to_raw=nag[0].sub)
    print("full_res_semantic_pred done")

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