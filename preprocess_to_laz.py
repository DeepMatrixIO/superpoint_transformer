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
- With --cluster, an extra ``instance`` dim (uint32) additionally groups
  the superpoints into object-instance-like clusters. This is an
  unsupervised, model-free step: adjacent superpoints (edges of the
  partition's reduced graph) are merged when their mean geometric
  features are similar enough (see `cluster_superpoints`). A superpoint
  is only a homogeneous patch, so this recovers coarser, object-scale
  groups on top of the raw partition.
- Unless --no-geof, the per-point geometric features (linearity,
  verticality, planarity, scattering, elevation) are written as scaled
  uint16 extra dims (near-lossless, LAZ-friendly), as in predict.py.

Cluster IDs are offset across tiles by default, so they are unique
across all tiles of one input file (use --per-tile-ids to disable).

The preprocessing itself is configured through Hydra: pick the
experiment with the ``experiment`` key and tweak any datamodule
parameter (voxel size, regularization, ...) with ``overrides``.

All run parameters are read from a single JSON config file, so each
experiment keeps its own reproducible config next to its data instead
of a long shell command. Only ``input`` and ``output_dir`` are
required; every other key falls back to the default listed in
`CONFIG_DEFAULTS`. ``input`` accepts a single path or a list, and each
entry may be a glob pattern (expanded here, so quoting in the shell is
unnecessary).

Usage:
    python preprocess_to_laz.py <config.json>

Example config (configs/preprocess_to_laz/rail_routes.json):
    {
        "input": "downloads/Rail_Routes/*.laz",
        "output_dir": "downloads/Rail_Routes/clusters",
        "steps": 5,
        "levels": [1, 2, 3],
        "cluster": true,
        "cluster_threshold": 1.0,
        "cluster_min_size": 100,
        "experiment": "semantic/dm_rails",
        "overrides": ["datamodule.voxel=0.35"]
    }
"""

import argparse
import gc
import glob
import importlib
import json
from pathlib import Path

import hydra
import laspy
import numpy as np
import torch
from torch_scatter import scatter_mean
from torch_geometric.transforms import Compose

from src.data import Data
from src.datasets.dm_rail_config import ID2TRAINID, CLASS_NAMES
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
    Hydra config, along with the dataset's `ID2TRAINID` label mapping and
    its `num_classes`. Unless `full_pipeline`, the pipeline is truncated
    right after `CutPursuitPartition`: the subsequent transforms
    (SegmentFeatures, RadiusHorizontalGraph, ...) only build the
    superpoint graph used for training and do not affect cluster
    assignments nor point-wise geometric features.
    """
    cfg = init_config(
        "train.yaml", overrides=[f"experiment={experiment}"] + list(overrides))
    transforms_dict = instantiate_datamodule_transforms(cfg.datamodule)
    pre_transform = transforms_dict['pre_transform']
    id2trainid = resolve_id2trainid(cfg)
    # `num_classes` drives the `y`-histogram size in `GridSampling3D`;
    # read it from the datamodule config so label sanitization stays
    # dataset-agnostic (see `build_tile_data`).
    num_classes = int(cfg.datamodule.num_classes)

    if full_pipeline:
        return pre_transform, id2trainid, num_classes

    names = [t.__class__.__name__ for t in pre_transform.transforms]
    partition_names = [
        n for n in names if n in ('CutPursuitPartition', 'GreedyContourPriorPartition')]
    if not partition_names:
        print("WARNING: no partition transform found in pre_transform, "
              "running the full pipeline")
        return pre_transform, id2trainid, num_classes
    i = names.index(partition_names[0])
    return Compose(pre_transform.transforms[:i + 1]), id2trainid, num_classes


def build_tile_data(
        pos, intensity, y, max_intensity, id2trainid, num_classes, rgb=None):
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
        # Sanitize void labels the same way the dataset readers do in
        # `base.py:sanitized_read_single_raw_cloud`. Datasets like
        # KITTI-360 map many raw classes to the ignore label (-1); left
        # as-is, these negatives crash the `y`-histogram voting in
        # `GridSampling3D` ("Mean aggregation only supports positive
        # integers"). By convention valid train IDs are [0, num_classes-1]
        # and void is folded into the last `num_classes` bin.
        data.y[(data.y < 0) | (data.y > num_classes)] = num_classes
    return data


def raw_to_level_index(nag, level):
    """Map each raw point of the tile to its superpoint index at the
    requested partition level (level >= 1).
    """
    idx = nag[0].sub.to_super_index()  # raw -> level-0 voxels
    for l in range(level):
        idx = nag[l].super_index[idx.to(nag[l].super_index.device)]
    return idx.cpu().numpy().astype(np.uint32)


def cluster_superpoints(
        nag, level, feature_keys, threshold, spatial_weight, min_size):
    """Group level-`level` superpoints into object-instance-like clusters
    by unsupervised, feature-gated region merging on the superpoint
    adjacency graph.

    A superpoint is an intentional over-segmentation (one homogeneous
    surface patch), not an object. To recover instances without any
    trained model, we merge *adjacent* superpoints — connected by an edge
    of `nag[level].edge_index`, the reduced graph the partition already
    produces — when they are similar enough:

      dissimilarity(i, j) = ||f_i - f_j||               # feature distance
                          + spatial_weight * d(i, j)/s  # spatial distance

    where `f` is the per-superpoint mean of the level-0 geometric
    features (standardized per feature so each contributes comparably),
    `d` is the centroid distance and `s` its median over all edges.
    Because feature distances dominate (keep `spatial_weight` small),
    geometric-feature similarity drives the merging while the adjacency
    requirement keeps every cluster spatially connected — so, e.g., a
    pole's superpoints merge together but the pole-to-ground edge is cut
    by the large verticality/elevation gap.

    Edges with dissimilarity <= `threshold` are kept; the connected
    components of the kept graph are the clusters. Components smaller than
    `min_size` level-0 points are then absorbed into their most similar
    neighbor (single ascending pass over the remaining, cut edges).

    Larger `threshold` -> fewer, larger clusters. Clustering is per-tile:
    an instance never spans two tiles.

    Returns `(labels, n_clusters)` with one cluster id per superpoint.
    """
    n = int(nag[level].num_nodes)
    if n == 0:
        return np.zeros(0, np.uint32), 0

    # Per-superpoint feature vector: the mean of the level-0 point
    # features over each superpoint. We read these from level 0 (rather
    # than nag[level]'s own segment features) because the level-0 point
    # features are always computed, whatever the SegmentFeatures config.
    super_index = nag.get_super_index(level)
    feats = []
    for key in feature_keys:
        f = getattr(nag[0], key, None)
        if f is None:
            print(f"  clustering: level-0 feature '{key}' not found, skipping")
            continue
        f = f.float().view(nag[0].num_nodes, -1)
        feats.append(scatter_mean(f, super_index.to(f.device), dim=0))
    if not feats:
        raise ValueError(
            "No usable feature for superpoint clustering; check "
            "--cluster-features against the level-0 point features")
    F = torch.cat(feats, dim=1).cpu().numpy().astype(np.float64)  # [n, D]

    # Standardize each feature so all weigh in comparably (the geometric
    # features live in [0, 1] while elevation is in meters)
    std = F.std(axis=0)
    std[std < 1e-6] = 1.0
    F = (F - F.mean(axis=0)) / std

    pos = nag[level].pos.cpu().numpy().astype(np.float64)  # [n, 3]

    # Undirected superpoint edges, self-loops removed
    ei = nag[level].edge_index.cpu().numpy()
    src, dst = ei[0], ei[1]
    keep_edge = src != dst
    src, dst = src[keep_edge], dst[keep_edge]

    # Feature-dominated edge dissimilarity
    feat_d = np.linalg.norm(F[src] - F[dst], axis=1)
    spat_d = np.linalg.norm(pos[src] - pos[dst], axis=1)
    scale = np.median(spat_d) if spat_d.size else 1.0
    scale = scale if scale > 0 else 1.0
    w = feat_d + spatial_weight * spat_d / scale

    # Union-find. `size` counts level-0 points so `min_size` is expressed
    # in points, consistent with the partition's `cutoff`.
    parent = np.arange(n)
    node_size = getattr(nag[level], 'node_size', None)
    size = node_size.cpu().numpy().astype(np.int64).reshape(-1) \
        if node_size is not None else np.ones(n, np.int64)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    # Merge along kept edges (dissimilarity below the threshold)
    order = np.argsort(w, kind='stable')
    below = w[order] <= threshold
    for e in order[below]:
        union(int(src[e]), int(dst[e]))

    # Absorb under-sized components into their weakest (most similar)
    # remaining boundary edge, smallest dissimilarity first
    if min_size > 1:
        for e in order[~below]:
            i, j = find(int(src[e])), find(int(dst[e]))
            if i != j and (size[i] < min_size or size[j] < min_size):
                union(i, j)

    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.uint32), int(labels.max()) + 1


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


def process_file(filepath, pre_transform, id2trainid, num_classes, args):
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
    start = time.time()
    tiles = compute_tile_indices(pos, args.steps)
    print(f"Time taken: {time.time()-start} seconds")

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

    # Running per-field offsets making cluster/instance IDs unique
    # across all tiles of this file
    id_offsets = {}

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
            num_classes,
            rgb=tuple(c[idx] for c in rgb) if rgb is not None else None)
        nag = pre_transform(data)
        if args.print_nag_scores:
            print(f"nag: {nag}")
            print(f"oracle: {nag[0].semantic_segmentation_oracle(len(CLASS_NAMES))}")

        max_level = nag.num_levels - 1
        bad = [l for l in args.levels if not 1 <= l <= max_level]
        if bad:
            raise ValueError(
                f"Requested partition level(s) {bad} but the NAG only has "
                f"levels 1..{max_level}")
        if args.cluster and not 1 <= args.cluster_level <= max_level:
            raise ValueError(
                f"--cluster-level {args.cluster_level} is out of the NAG's "
                f"levels 1..{max_level}")

        # Per-point superpoint index for each requested level, plus,
        # optionally, the merged object-instance id from clustering the
        # superpoints. `field_num_ids` is the number of distinct ids in
        # the tile, used to keep ids unique across tiles.
        cluster_fields = {}
        field_num_ids = {}
        for level in args.levels:
            name = "cluster" if len(args.levels) == 1 \
                else f"cluster_level{level}"
            cluster_fields[name] = raw_to_level_index(nag, level)
            field_num_ids[name] = int(nag[level].num_nodes)

        n_inst = None
        if args.cluster:
            sp_labels, n_inst = cluster_superpoints(
                nag, args.cluster_level, args.cluster_features,
                args.cluster_threshold, args.cluster_spatial_weight,
                args.cluster_min_size)
            raw_sp = raw_to_level_index(nag, args.cluster_level)
            cluster_fields[args.instance_field] = sp_labels[raw_sp]
            field_num_ids[args.instance_field] = n_inst

        if not per_tile_ids:
            for name in cluster_fields:
                off = id_offsets.get(name, 0)
                cluster_fields[name] = cluster_fields[name] + np.uint32(off)
                id_offsets[name] = off + field_num_ids[name]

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
            inst = f", instances: {n_inst}" if n_inst is not None else ""
            print(f"[{i + 1}/{num_tiles}] tile done "
                  f"({len(idx)} points, superpoints per level: {n_sp}"
                  f"{inst}) {time.time() - start:.1f}s")
        else:
            write_output_laz(
                out_path, scales, offsets,
                X[idx], Y[idx], Z[idx],
                intensity[idx] if intensity is not None else None,
                classification[idx] if classification is not None else None,
                tuple(c[idx] for c in rgb) if rgb is not None else None,
                cluster_fields, geof_fields)
            n_sp = {l: int(nag[l].num_nodes) for l in args.levels}
            inst = f", instances: {n_inst}" if n_inst is not None else ""
            print(f"[{i + 1}/{num_tiles}] {out_path} "
                  f"({len(idx)} points, superpoints per level: {n_sp}"
                  f"{inst}) {time.time() - start:.1f}s")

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
        print(f"{merged_path} ({num_points} points, total ids per field: "
              f"{ {k: int(v) for k, v in id_offsets.items()} }) "
              f"{time.time() - start:.1f}s")


# Every run parameter with its default value. Keys map one-to-one to
# the attributes `process_file`/`main` read off `args`. Only `input`
# and `output_dir` are required (their default `None` means "must be
# set in the JSON config"); everything else is optional.
#
#   input                  : str or [str] of input LAS/LAZ path(s); each
#                            entry may be a glob pattern.
#   output_dir             : output directory for the LAZ files.
#   steps                  : recursive tiling steps -> 2**steps tiles per
#                            input file (6 = 64 tiles, matching dm_rails
#                            pc_tiling). 0 processes a whole file at once
#                            (may OOM on large clouds).
#   levels                 : partition level(s) to export. A single level
#                            is named 'cluster', otherwise 'cluster_level<L>'.
#   cluster                : also cluster superpoints into object-instance
#                            -like groups (unsupervised) into `instance_field`.
#   cluster_level          : partition level whose superpoints are clustered.
#   cluster_features       : level-0 point features used for the clustering
#                            similarity.
#   cluster_threshold      : max dissimilarity for two adjacent superpoints
#                            to be merged (larger -> fewer, larger instances).
#   cluster_spatial_weight : weight of the centroid distance in the merge
#                            dissimilarity (keep < 1 so features have priority).
#   cluster_min_size       : instances smaller than this many level-0 points
#                            are merged into their most similar neighbor.
#   instance_field         : name of the extra dim holding the instance ids.
#   experiment             : Hydra experiment config providing the datamodule
#                            pre_transform.
#   overrides              : extra Hydra overrides, e.g.
#                            ["datamodule.voxel=0.35"].
#   no_geof                : do not write the geometric feature extra dims.
#   full_pre_transform     : run the complete pre_transform pipeline instead
#                            of stopping after the partition transform.
#   single_file            : write one merged LAZ per input file instead of
#                            per-tile files (cluster IDs always globally offset).
#   per_tile_ids           : restart cluster IDs at 0 in every tile.
#   skip_existing          : skip outputs that already exist.
#   max_intensity          : clip value used to normalize intensity to [0, 1].
CONFIG_DEFAULTS = {
    "input": None,
    "output_dir": None,
    "steps": 6,
    "levels": [1],
    "cluster": False,
    "cluster_level": 1,
    "cluster_features": GEOF_DIMS,
    "cluster_threshold": 1.0,
    "cluster_spatial_weight": 0.3,
    "cluster_min_size": 100,
    "instance_field": "instance",
    "experiment": "semantic/dm_rails",
    "overrides": [],
    "no_geof": False,
    "full_pre_transform": False,
    "single_file": False,
    "per_tile_ids": False,
    "skip_existing": False,
    "max_intensity": 65535,
}


def load_run_config(config_path):
    """Read the run parameters from a JSON file and return them as an
    `argparse.Namespace`, so `process_file`/`main` can keep reading them
    off `args.<name>`. Unknown keys are rejected (typo guard) and missing
    keys fall back to `CONFIG_DEFAULTS`.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")
    with open(config_path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(
            f"Config file {config_path} must contain a JSON object, got "
            f"{type(raw).__name__}.")

    unknown = set(raw) - set(CONFIG_DEFAULTS)
    if unknown:
        raise ValueError(
            f"Unknown config key(s) {sorted(unknown)} in {config_path}. "
            f"Valid keys: {sorted(CONFIG_DEFAULTS)}.")

    cfg = dict(CONFIG_DEFAULTS)
    cfg.update(raw)

    for key in ("input", "output_dir"):
        if cfg[key] is None:
            raise ValueError(f"Config key '{key}' is required in {config_path}.")

    # `input` may be a single path/glob or a list of them; expand globs
    # here so shell quoting is not needed
    patterns = cfg["input"]
    if isinstance(patterns, str):
        patterns = [patterns]
    inputs = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        if matches:
            inputs.extend(Path(m) for m in matches)
        else:
            # Not a glob (or matched nothing): keep as-is so the missing
            # -file error below points at the intended path
            inputs.append(Path(pattern))
    cfg["input"] = inputs
    cfg["output_dir"] = Path(cfg["output_dir"])

    return argparse.Namespace(**cfg)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess LAS/LAZ clouds with the SPT pre_transform "
                    "and export LAZ tiles with per-point superpoint "
                    "('cluster') IDs. All run parameters are read from a "
                    "JSON config file (see CONFIG_DEFAULTS).")
    parser.add_argument(
        "config", type=Path,
        help="JSON config file with the run parameters. Required keys: "
             "'input' and 'output_dir'; all others fall back to their "
             "defaults.")
    args = load_run_config(parser.parse_args().config)

    if args.steps < 0:
        raise ValueError("`steps` must be >= 0.")
    if any(l < 1 for l in args.levels):
        raise ValueError("`levels` must all be >= 1 (level 0 is the "
                         "voxel level, not a superpoint level).")
    if not args.input:
        raise ValueError("`input` did not resolve to any file.")
    for f in args.input:
        if not Path(f).exists():
            raise FileNotFoundError(f"Input file does not exist: {f}")

    pre_transform, id2trainid, num_classes = load_pre_transform(
        args.experiment, args.overrides,
        full_pipeline=args.full_pre_transform)
    print("Loaded pre_transform:")
    for t in pre_transform.transforms:
        print(f"  - {t.__class__.__name__}")

    for f in args.input:
        process_file(f, pre_transform, id2trainid, num_classes, args)


if __name__ == "__main__":
    main()
