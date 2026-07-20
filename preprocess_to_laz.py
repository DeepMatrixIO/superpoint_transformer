#!/usr/bin/env python3
"""Run the SPT `pre_transform` preprocessing on raw LAS/LAZ clouds and
export LAZ tiles where every raw point carries the superpoint
("cluster") it belongs to.

Each input cloud is split into ``2**steps`` tiles with the same
recursive principal-XY-direction median split as the dataset's
`pc_tiling` (reusing `export_recursive_tiles_laz.compute_tile_indices`),
so huge routes fit in GPU memory. Each tile is preprocessed with the
datamodule's `pre_transform` pipeline (voxelization, KNN, geometric
features, ground elevation, CutPursuitPartition, ...) and written as
one output LAZ per tile — or one merged LAZ per input file with
--single-file. In both cases:

- XYZ is copied as raw LAS integers with the source scale/offset, so
  coordinates round-trip bit-exact.
- Intensity, classification and RGB (when present) are copied through.
- One ``cluster`` extra dim (uint32) per requested partition level maps
  each raw point to its superpoint. With a single level (default), the
  field is named ``cluster``; with several, ``cluster_level<L>``.
- Unless --no-geof, the per-point geometric features (linearity,
  verticality, planarity, scattering, elevation) are written as scaled
  uint16 extra dims (near-lossless, LAZ-friendly), as in predict.py.

Cluster IDs are offset across tiles by default, so they are unique
across all tiles of one input file (use --per-tile-ids to disable).

The preprocessing itself is configured through Hydra: pick the
experiment with --experiment and tweak any datamodule parameter (voxel
size, regularization, ...) with --overrides.

Examples:
    # Level-1 superpoints, 64 tiles per route, dm_rails preprocessing
    python preprocess_to_laz.py \
        --input downloads/Rail_Routes/*.laz \
        --output-dir downloads/Rail_Routes/clusters

    # All three partition levels, coarser voxel, 32 tiles
    python preprocess_to_laz.py \
        --input downloads/Rail_Routes/Rail_Lenox_to_Chamblee_utm.laz \
        --output-dir downloads/Rail_Routes/clusters \
        --steps 5 --levels 1 2 3 \
        --overrides datamodule.voxel=0.35
"""

import argparse
import gc
import importlib
from pathlib import Path

import hydra
import laspy
import numpy as np
import torch
from torch_geometric.transforms import Compose

from src.data import Data
from src.transforms import instantiate_datamodule_transforms
from src.utils import init_config
from src.utils.color import to_float_rgb
import time

from export_recursive_tiles_laz import compute_tile_indices


GEOF_DIMS = ['linearity', 'verticality', 'planarity', 'scattering', 'elevation']


def resolve_id2trainid(cfg):
    """Return the `ID2TRAINID` label mapping of the dataset targeted by
    the resolved config's datamodule.

    The mapping must match the datamodule's `num_classes` (which drives
    the `y`-histogram size in `GridSampling3D`): applying a table from a
    different dataset produces train IDs outside `[0, num_classes]` and
    crashes the histogram with a CUDA index-out-of-bounds. Rather than
    hardcoding one dataset's table, we look it up from the datamodule's
    `_DATASET_CLASS` module so the same script works for any experiment.
    """
    dm_cls = hydra.utils.get_class(cfg.datamodule._target_)
    dataset_cls = getattr(dm_cls, '_DATASET_CLASS', None)
    if dataset_cls is None:
        raise RuntimeError(
            f"Cannot resolve the dataset class for datamodule "
            f"{cfg.datamodule._target_}: no `_DATASET_CLASS` attribute.")
    module = importlib.import_module(dataset_cls.__module__)
    if not hasattr(module, 'ID2TRAINID'):
        raise RuntimeError(
            f"Dataset module '{dataset_cls.__module__}' does not define "
            f"`ID2TRAINID`; cannot remap raw LAS classes to train IDs.")
    return np.asarray(module.ID2TRAINID)


def load_pre_transform(experiment, overrides, full_pipeline=False):
    """Instantiate the datamodule's `pre_transform` pipeline from the
    Hydra config, along with the dataset's `ID2TRAINID` label mapping.
    Unless `full_pipeline`, the pipeline is truncated right after
    `CutPursuitPartition`: the subsequent transforms (SegmentFeatures,
    RadiusHorizontalGraph, ...) only build the superpoint graph used for
    training and do not affect cluster assignments nor point-wise
    geometric features.
    """
    cfg = init_config(
        "train.yaml", overrides=[f"experiment={experiment}"] + list(overrides))
    transforms_dict = instantiate_datamodule_transforms(cfg.datamodule)
    pre_transform = transforms_dict['pre_transform']
    id2trainid = resolve_id2trainid(cfg)

    if full_pipeline:
        return pre_transform, id2trainid

    names = [t.__class__.__name__ for t in pre_transform.transforms]
    partition_names = [
        n for n in names if n in ('CutPursuitPartition', 'GreedyContourPriorPartition')]
    if not partition_names:
        print("WARNING: no partition transform found in pre_transform, "
              "running the full pipeline")
        return pre_transform, id2trainid
    i = names.index(partition_names[0])
    return Compose(pre_transform.transforms[:i + 1]), id2trainid


def build_tile_data(pos, intensity, y, max_intensity, id2trainid, rgb=None):
    """Build the input `Data` for one tile, mimicking what the dataset
    reader produces: local float32 positions, [0, 1] intensity, [0, 1]
    RGB colors and train-ID semantic labels.
    """
    data = Data()
    pos_offset = pos.min(dim=0).values
    data.pos = (pos - pos_offset).float()
    data.pos_offset = pos_offset
    if intensity is not None:
        data.intensity = torch.from_numpy(
            intensity.astype(np.float32)).clip(min=0, max=max_intensity) \
            / max_intensity
    if rgb is not None:
        # Match the dataset readers: uint16 color in [0, 65535] -> [0, 1].
        # Needed when 'rgb'/'hsv' are part of the datamodule's point/
        # partition features (e.g. celltowers).
        data.rgb = to_float_rgb(torch.stack([
            torch.from_numpy(c.astype(np.float32) / 65535) for c in rgb],
            dim=-1))
    if y is not None:
        # Clamp before remapping so out-of-range LAS classes fall in the
        # 'ignored' bucket instead of crashing the lookup
        y = np.minimum(y.astype(np.int64), len(id2trainid) - 1)
        data.y = torch.from_numpy(id2trainid)[torch.from_numpy(y)]
    return data


def raw_to_level_index(nag, level):
    """Map each raw point of the tile to its superpoint index at the
    requested partition level (level >= 1).
    """
    idx = nag[0].sub.to_super_index()  # raw -> level-0 voxels
    for l in range(level):
        idx = nag[l].super_index[idx.to(nag[l].super_index.device)]
    return idx.cpu().numpy().astype(np.uint32)


def write_output_laz(
        path, header_scales, header_offsets, X, Y, Z, intensity,
        classification, rgb, cluster_fields, geof_fields):
    """Write one output LAZ (a tile or a whole merged cloud).
    Coordinates are copied as raw integers with the source quantization,
    so they round-trip bit-exact. LAS 1.4 point format 6/7 keeps the
    full [0, 255] classification range.
    """
    point_format = 7 if rgb is not None else 6
    header = laspy.LasHeader(version="1.4", point_format=point_format)
    header.scales = header_scales
    header.offsets = header_offsets

    las = laspy.LasData(header)
    las.points = laspy.ScaleAwarePointRecord.zeros(len(X), header=header)
    las.X, las.Y, las.Z = X, Y, Z
    if intensity is not None:
        las.intensity = intensity
    if classification is not None:
        las.classification = classification
    if rgb is not None:
        las.red, las.green, las.blue = rgb

    for name, values in cluster_fields.items():
        las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=np.uint32))
        las[name] = values

    for name, values in geof_fields.items():
        # Quantize to a scaled uint16 extra dim: near-lossless for the
        # small dynamic range of the geometric features, and far more
        # LAZ-compressible than raw float32 (see predict.py)
        values = values.astype(np.float64)
        vmin, vmax = float(values.min()), float(values.max())
        scale = max((vmax - vmin) / 65535.0, 1e-9)
        las.add_extra_dim(laspy.ExtraBytesParams(
            name=name,
            type=np.uint16,
            scales=np.array([scale]),
            offsets=np.array([vmin])))
        las[name] = values

    las.update_header()
    las.write(str(path))


def process_file(filepath, pre_transform, id2trainid, args):
    filepath = Path(filepath)
    print(f"\n=== {filepath} ===")
    start = time.time()
    las = laspy.read(str(filepath))
    dims = set(las.point_format.dimension_names)
    num_points = len(las.points)
    print(f"Read {num_points} points {time.time() - start:.1f}s, dims: {dims}")

    # Raw integer coordinates and source quantization, copied verbatim
    # to the output tiles
    X = np.asarray(las.X)
    Y = np.asarray(las.Y)
    Z = np.asarray(las.Z)
    scales = np.asarray(las.header.scales, dtype=np.float64)
    offsets = np.asarray(las.header.offsets, dtype=np.float64)

    intensity = np.asarray(las.intensity) if "intensity" in dims else None
    classification = np.asarray(las.classification) \
        if "classification" in dims else None
    rgb = tuple(np.asarray(las[k]) for k in ("red", "green", "blue")) \
        if {"red", "green", "blue"}.issubset(dims) else None
    del las

    # Local float32 coordinates for tiling and preprocessing
    pos = torch.stack([
        torch.from_numpy((c - c.min()).astype(np.float32) * np.float32(s))
        for c, s in zip((X, Y, Z), scales)], dim=-1)

    num_tiles = 2 ** args.steps
    print(f"Computing {num_tiles} tiles (steps={args.steps}) ...")
    tiles = compute_tile_indices(pos, args.steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    zero_pad = len(str(num_tiles - 1))
    stem = filepath.stem

    single_file = args.single_file
    per_tile_ids = args.per_tile_ids
    if single_file:
        if per_tile_ids:
            print("WARNING: --per-tile-ids is ignored with --single-file, "
                  "cluster IDs are always globally offset in a merged "
                  "output")
            per_tile_ids = False
        merged_path = args.output_dir / f"{stem}_clusters.laz"
        if args.skip_existing and merged_path.exists():
            print(f"{merged_path} exists, skipping")
            return
        # Full-size buffers the per-tile results are scattered into,
        # in original point order. Geometric features are kept as
        # float32 until the final write, where a global quantization
        # scale is computed
        merged_cluster = {}
        merged_geof = {}

    # Running per-level offsets making cluster IDs unique across all
    # tiles of this file
    id_offsets = {level: 0 for level in args.levels}

    for i, idx in enumerate(tiles):
        start = time.time()
        out_path = args.output_dir / f"{stem}_tile_{i:0{zero_pad}d}.laz"
        if not single_file and args.skip_existing and out_path.exists():
            print(f"[{i + 1}/{num_tiles}] {out_path} exists, skipping "
                  f"(WARNING: with global IDs, skipped tiles break the "
                  f"ID offsets of later tiles)")
            continue

        # Preserve the original point order within each tile
        idx = np.sort(idx.numpy())

        data = build_tile_data(
            pos[idx],
            intensity[idx] if intensity is not None else None,
            classification[idx] if classification is not None else None,
            args.max_intensity,
            id2trainid,
            rgb=tuple(c[idx] for c in rgb) if rgb is not None else None)
        nag = pre_transform(data)

        max_level = nag.num_levels - 1
        bad = [l for l in args.levels if not 1 <= l <= max_level]
        if bad:
            raise ValueError(
                f"Requested partition level(s) {bad} but the NAG only has "
                f"levels 1..{max_level}")

        cluster_fields = {}
        for level in args.levels:
            name = "cluster" if len(args.levels) == 1 \
                else f"cluster_level{level}"
            values = raw_to_level_index(nag, level)
            if not per_tile_ids:
                values = values + np.uint32(id_offsets[level])
                id_offsets[level] += nag[level].num_nodes
            cluster_fields[name] = values

        geof_fields = {}
        if not args.no_geof:
            raw_to_voxel = nag[0].sub.to_super_index().cpu().numpy()
            for name in GEOF_DIMS:
                attr = nag[0][name]
                if attr is None:
                    print(f"Geometric feature '{name}' not found, skipping")
                    continue
                geof_fields[name] = \
                    attr.cpu().numpy().squeeze()[raw_to_voxel]

        if single_file:
            for name, values in cluster_fields.items():
                if name not in merged_cluster:
                    merged_cluster[name] = np.zeros(num_points, np.uint32)
                merged_cluster[name][idx] = values
            for name, values in geof_fields.items():
                if name not in merged_geof:
                    merged_geof[name] = np.zeros(num_points, np.float32)
                merged_geof[name][idx] = values
            n_sp = {l: int(nag[l].num_nodes) for l in args.levels}
            print(f"[{i + 1}/{num_tiles}] tile done "
                  f"({len(idx)} points, superpoints per level: {n_sp})"
                  f" {time.time() - start:.1f}s")
        else:
            write_output_laz(
                out_path, scales, offsets,
                X[idx], Y[idx], Z[idx],
                intensity[idx] if intensity is not None else None,
                classification[idx] if classification is not None else None,
                tuple(c[idx] for c in rgb) if rgb is not None else None,
                cluster_fields, geof_fields)
            n_sp = {l: int(nag[l].num_nodes) for l in args.levels}
            print(f"[{i + 1}/{num_tiles}] {out_path} "
                  f"({len(idx)} points, superpoints per level: {n_sp})"
                  f" {time.time() - start:.1f}s")

        del nag, data
        gc.collect()
        torch.cuda.empty_cache()

    if single_file:
        start = time.time()
        print(f"Writing merged output {merged_path} ...")
        write_output_laz(
            merged_path, scales, offsets, X, Y, Z,
            intensity, classification, rgb,
            merged_cluster, merged_geof)
        n_sp = {level: int(id_offsets[level]) for level in args.levels}
        print(f"{merged_path} ({num_points} points, superpoints per "
              f"level: {n_sp}) {time.time() - start:.1f}s")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Preprocess LAS/LAZ clouds with the SPT pre_transform "
                    "and export LAZ tiles with per-point superpoint "
                    "('cluster') IDs.")
    parser.add_argument(
        "--input", required=True, type=Path, nargs="+",
        help="Input LAS/LAZ file(s).")
    parser.add_argument(
        "--output-dir", required=True, type=Path,
        help="Output directory for the tile LAZ files.")
    parser.add_argument(
        "--steps", default=6, type=int,
        help="Recursive tiling steps: 2**steps tiles per input file "
             "(default: 6, i.e. 64 tiles, matching dm_rails pc_tiling). "
             "Use 0 to process a whole file in one go (may OOM on large "
             "clouds).")
    parser.add_argument(
        "--levels", default=[1], type=int, nargs="+",
        help="Partition level(s) to export (default: 1, the primary "
             "level used for training). With a single level the field "
             "is named 'cluster', otherwise 'cluster_level<L>'.")
    parser.add_argument(
        "--experiment", default="semantic/dm_rails",
        help="Hydra experiment config providing the datamodule "
             "pre_transform (default: semantic/dm_rails).")
    parser.add_argument(
        "--overrides", default=[], nargs="*",
        help="Extra Hydra overrides, e.g. datamodule.voxel=0.35 "
             "'datamodule.pcp_regularization=[0.1,0.2,0.6]'.")
    parser.add_argument(
        "--no-geof", action="store_true",
        help="Do not write the geometric feature extra dims "
             f"({', '.join(GEOF_DIMS)}).")
    parser.add_argument(
        "--full-pre-transform", action="store_true",
        help="Run the complete pre_transform pipeline instead of "
             "stopping after the partition transform (slower, no effect "
             "on the exported fields).")
    parser.add_argument(
        "--single-file", action="store_true",
        help="Write one merged LAZ per input file "
             "('<stem>_clusters.laz', original point order) instead of "
             "per-tile files. Tiling is still used internally for "
             "memory; cluster IDs are always globally offset. Needs "
             "enough RAM to buffer the whole cloud plus its extra dims.")
    parser.add_argument(
        "--per-tile-ids", action="store_true",
        help="Restart cluster IDs at 0 in every tile instead of "
             "offsetting them to be unique across all tiles of a file.")
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip outputs that already exist. For per-tile outputs "
             "this is only consistent with --per-tile-ids (with global "
             "IDs, skipping changes the offsets of subsequent tiles); "
             "with --single-file it skips whole input files.")
    parser.add_argument(
        "--max-intensity", default=65535, type=float,
        help="Clip value used to normalize intensity to [0, 1] "
             "(default: 65535).")
    return parser


def main():
    args = build_parser().parse_args()
    if args.steps < 0:
        raise ValueError("`--steps` must be >= 0.")
    if any(l < 1 for l in args.levels):
        raise ValueError("`--levels` must all be >= 1 (level 0 is the "
                         "voxel level, not a superpoint level).")
    for f in args.input:
        if not Path(f).exists():
            raise FileNotFoundError(f"Input file does not exist: {f}")

    pre_transform, id2trainid = load_pre_transform(
        args.experiment, args.overrides,
        full_pipeline=args.full_pre_transform)
    print("Loaded pre_transform:")
    for t in pre_transform.transforms:
        print(f"  - {t.__class__.__name__}")

    for f in args.input:
        process_file(f, pre_transform, id2trainid, args)


if __name__ == "__main__":
    main()
