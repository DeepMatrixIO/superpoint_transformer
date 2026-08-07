from pathlib import Path
import importlib

import laspy
import numpy as np
import torch
from src.data import Data
from src.utils import init_config
from src.transforms import instantiate_datamodule_transforms
from src.utils.color import to_float_rgb
import hydra


# Default experiment / dataset config used when none is given on the CLI
DEFAULT_EXPERIMENT = 'semantic/dm_rails'
DEFAULT_DATASET_CONFIG = 'dm_rail_config'

# Intensity is normalized by a dataset-specific maximum, matching the
# convention of each dataset's own raw cloud reader. Datasets absent from
# this table use the LAS-native 16-bit maximum.
DEFAULT_MAX_INTENSITY = 65535
MAX_INTENSITY_BY_CONFIG = {
    'dales_config': 60000,  # see `read_dales_tile` in src/datasets/dales.py
}

EXTRA_DIMS = ['linearity', 'verticality', 'planarity', 'scattering', 'elevation']


def load_dataset_config(name):
    """Import a dataset config module by name and return it.

    :param name: str
        Name of the config module under `src.datasets`, with or without
        the package prefix, e.g. 'dales_config' or
        'src.datasets.dales_config'
    """
    module_name = name if '.' in name else f'src.datasets.{name}'
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ImportError(
            f"Could not import dataset config '{module_name}'. Expected a "
            f"module under src/datasets/, e.g. 'dm_rail_config' or "
            f"'dales_config'.") from e

    if not hasattr(module, 'ID2TRAINID'):
        raise AttributeError(
            f"Dataset config '{module_name}' does not define ID2TRAINID, "
            f"which is required to map LAS classification codes to train IDs.")

    return module


def build_trainid2id(id2trainid):
    """Build a reverse mapping from train IDs back to original LAS
    classification IDs. Uses the first original ID found for each
    train ID.

    :param id2trainid: np.ndarray
        The dataset's forward LAS ID -> train ID mapping
    """
    trainid2id = {}
    for original_id, train_id in enumerate(id2trainid):
        if train_id not in trainid2id:
            trainid2id[train_id] = original_id
    max_train_id = max(trainid2id.keys())
    return np.array([trainid2id.get(i, 0) for i in range(max_train_id + 1)])


def detect_input_features(cfg):
    """Infer which point attributes must be read from the LAS file, based
    on the features the datamodule declares for the partition and for
    training. Reading an attribute the config never consumes only wastes
    memory, while missing one breaks the transforms.

    :param cfg: DictConfig
        A composed config whose `datamodule` declares `point_hf` and
        `partition_hf`
    """
    hf = []
    for key in ['point_hf', 'partition_hf']:
        hf += list(cfg.datamodule.get(key, []) or [])

    rgb = any(k in hf for k in ['rgb', 'hsv', 'lab'])
    intensity = 'intensity' in hf

    print(f"input features from config: rgb={rgb}, intensity={intensity}")
    return rgb, intensity


def read_local_tile(
        filepath,
        id2trainid,
        xyz=True,
        rgb=False,
        intensity=True,
        semantic=True,
        instance=False,
        remap=True,
        max_intensity=DEFAULT_MAX_INTENSITY):
    """
        Read a tile saved as LAS/LAZ.

        :param filepath: str
            Absolute path to the LAS file
        :param id2trainid: np.ndarray
            Mapping from the dataset's LAS classification IDs to train IDs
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
            Whether semantic labels should be mapped from their dataset ID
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
        y = torch.LongTensor(las['classification'].astype('int64'))
        if remap:
            # Unlabeled tiles may carry classification codes outside the
            # dataset's mapping table, which would index out of bounds
            n_id = id2trainid.shape[0]
            n_out = int((y >= n_id).sum())
            if n_out > 0:
                print(f"WARNING: {n_out} points have a classification code "
                      f">= {n_id} (outside the '{Path(filepath).name}' dataset "
                      f"mapping); clamping them to {n_id - 1}")
                y = y.clamp(max=n_id - 1)
            data.y = torch.from_numpy(id2trainid)[y]
        else:
            data.y = y
        print(f"y shape: {data.y.shape}")
    # Populate data with point panoptic segmentation labels
    if instance:
        raise NotImplementedError("The dataset does not contain instance labels.")

    return data, las


def write_results_to_laz(
        las,
        nag,
        nag_level=0,
        raw_semseg_y=None,
        output_path=None,
        trainid2id=None,
        remap=True,
        extra_dims=None):

    if extra_dims is None:
        extra_dims = EXTRA_DIMS

    if raw_semseg_y is not None:
        labels = raw_semseg_y.cpu().numpy() #.astype(np.uint8)
        if remap:
            if trainid2id is None:
                raise ValueError(
                    "trainid2id is required to remap predictions back to the "
                    "dataset's LAS classification IDs")
            labels = trainid2id[labels]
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

def process_local_tile(
        filepath,
        output_path=None,
        ckpt_path=None,
        experiment=DEFAULT_EXPERIMENT,
        dataset_config=DEFAULT_DATASET_CONFIG,
        max_intensity=None):
    cfg = init_config("train.yaml", overrides=[f"experiment={experiment}"])
    transforms_dict = instantiate_datamodule_transforms(cfg.datamodule)
    print(f"loaded transforms_dict for experiment '{experiment}'")

    dataset_cfg = load_dataset_config(dataset_config)
    id2trainid = dataset_cfg.ID2TRAINID
    trainid2id = build_trainid2id(id2trainid)
    print(f"loaded dataset config '{dataset_config}' "
          f"({cfg.datamodule.num_classes} classes)")

    if max_intensity is None:
        max_intensity = MAX_INTENSITY_BY_CONFIG.get(
            dataset_config, DEFAULT_MAX_INTENSITY)

    rgb, intensity = detect_input_features(cfg)

    local_data, las = read_local_tile(
        filepath=filepath,
        id2trainid=id2trainid,
        rgb=rgb,
        intensity=intensity,
        max_intensity=max_intensity,
        semantic=False,
        remap=True)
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

    write_results_to_laz(
        las, nag, 0, raw_semseg_y, output_path, trainid2id=trainid2id)
    print(f"wrote results to {output_path}")

def main(
        filepath,
        output_path=None,
        ckpt_path=None,
        experiment=DEFAULT_EXPERIMENT,
        dataset_config=DEFAULT_DATASET_CONFIG,
        max_intensity=None):
    print(f"processing {filepath} to {output_path}")
    process_local_tile(
        filepath, output_path, ckpt_path, experiment, dataset_config,
        max_intensity)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--filepath", type=str, required=True)
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output LAZ file path (default: <input>_predicted.laz)")
    parser.add_argument("-c", "--ckpt", type=str, default=None,
                        help="Checkpoint file path")
    parser.add_argument("-e", "--experiment", type=str,
                        default=DEFAULT_EXPERIMENT,
                        help="Experiment config to compose the transforms and "
                             "model from, as a Hydra override path relative to "
                             "configs/experiment/, e.g. 'semantic/dm_rails' "
                             "(terrestrial) or 'semantic/dales' (aerial). "
                             f"Default: {DEFAULT_EXPERIMENT}")
    parser.add_argument("-d", "--dataset-config", type=str,
                        default=DEFAULT_DATASET_CONFIG,
                        help="Dataset config module under src/datasets/ "
                             "providing ID2TRAINID, e.g. 'dm_rail_config' or "
                             "'dales_config'. Must match --experiment. "
                             f"Default: {DEFAULT_DATASET_CONFIG}")
    parser.add_argument("--max-intensity", type=float, default=None,
                        help="Value used to clip intensity before normalizing "
                             "to [0, 1]. Defaults to the dataset's own "
                             "convention (60000 for DALES, else 65535)")
    args = parser.parse_args()

    if args.ckpt is None:
        args.ckpt = "/home/dmadmin/workspace/superpoint_transformer/logs/train/runs/2026-03-27_13-44-37/checkpoints/last.ckpt"

    main(args.filepath, args.output, args.ckpt, args.experiment,
         args.dataset_config, args.max_intensity)
