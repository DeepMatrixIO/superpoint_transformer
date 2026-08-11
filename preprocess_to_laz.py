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

When the input clouds carry semantic labels, the quality of every
exported clustering is measured with the *partition oracle*: each
cluster is assumed to predict the dominant label among its points, which
is the best a model could ever do with this partition. The resulting
per-class IoU (plus mIoU, OA and mAcc) is printed for every tile and
accumulated per input file and over the whole run, then written to
``<output_dir>/<config_name>_metrics.txt``. The level-0 voxels are
scored too, as the ceiling the coarser levels should be read against.
Set ``no_metrics`` to skip.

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
import time
from pathlib import Path

import hydra
import laspy
import numpy as np
import torch
from torch_geometric.transforms import Compose
from torch_scatter import scatter_mean, scatter_sum

from export_recursive_tiles_laz import compute_tile_indices
from src.data import Data
from src.metrics import ConfusionMatrix
from src.transforms import instantiate_datamodule_transforms
from src.utils import init_config
from src.utils.color import to_float_rgb

GEOF_DIMS = ['linearity', 'verticality', 'planarity', 'scattering', 'elevation',
            'curvature',
            'length',
            'surface',
            'volume',
            # 'normal',
            'density',
            'intensity']

def resolve_dataset_module(cfg):
    """Return the python module defining the dataset targeted by the
    resolved config's datamodule.

    Dataset-specific constants (`ID2TRAINID`, `CLASS_NAMES`) must match
    the experiment at hand rather than be hardcoded for one dataset, so
    we look them up in the module of the datamodule's `_DATASET_CLASS`.
    """
    dm_cls = hydra.utils.get_class(cfg.datamodule._target_)
    dataset_cls = getattr(dm_cls, '_DATASET_CLASS', None)
    if dataset_cls is None:
        raise RuntimeError(
            f"Cannot resolve the dataset class for datamodule "
            f"{cfg.datamodule._target_}: no `_DATASET_CLASS` attribute.")
    return importlib.import_module(dataset_cls.__module__)


def resolve_id2trainid(cfg):
    """Return the `ID2TRAINID` label mapping of the dataset targeted by
    the resolved config's datamodule.

    The mapping must match the datamodule's `num_classes` (which drives
    the `y`-histogram size in `GridSampling3D`): applying a table from a
    different dataset produces train IDs outside `[0, num_classes]` and
    crashes the histogram with a CUDA index-out-of-bounds.
    """
    module = resolve_dataset_module(cfg)
    if not hasattr(module, 'ID2TRAINID'):
        raise RuntimeError(
            f"Dataset module '{module.__name__}' does not define "
            f"`ID2TRAINID`; cannot remap raw LAS classes to train IDs.")
    return np.asarray(module.ID2TRAINID)


def resolve_class_names(cfg, num_classes):
    """Return the name of each of the `num_classes` valid classes, for
    pretty-printing the per-class IoU.

    Datasets append an 'ignored'/'void' name to `CLASS_NAMES` (and some
    do not), so the list is truncated to the valid classes and padded
    with placeholders if too short.
    """
    module = resolve_dataset_module(cfg)
    names = [str(n) for n in getattr(module, 'CLASS_NAMES', None) or []]
    names = names[:num_classes]
    names += [f'class_{i}' for i in range(len(names), num_classes)]
    return names


def load_pre_transform(experiment, overrides, full_pipeline=False):
    """Instantiate the datamodule's `pre_transform` pipeline from the
    Hydra config, along with the dataset's `ID2TRAINID` label mapping,
    its `num_classes` and its class names. Unless `full_pipeline`, the
    pipeline is truncated right after `CutPursuitPartition`: the
    subsequent transforms (SegmentFeatures, RadiusHorizontalGraph, ...)
    only build the superpoint graph used for training and do not affect
    cluster assignments nor point-wise geometric features.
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
    class_names = resolve_class_names(cfg, num_classes)

    if full_pipeline:
        return pre_transform, id2trainid, num_classes, class_names

    names = [t.__class__.__name__ for t in pre_transform.transforms]
    partition_names = [
        n for n in names if n in ('CutPursuitPartition', 'GreedyContourPriorPartition')]
    if not partition_names:
        print("WARNING: no partition transform found in pre_transform, "
              "running the full pipeline")
        return pre_transform, id2trainid, num_classes, class_names
    i = names.index(partition_names[0])
    return Compose(pre_transform.transforms[:i + 1]), id2trainid, num_classes, \
        class_names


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


def oracle_confusion_matrix(y_hist, num_classes):
    """Confusion matrix of the *partition oracle* for one clustering.

    The oracle is the best model this partition could ever support: each
    cluster predicts the dominant (non-void) label among the points it
    holds. The IoUs derived from this confusion matrix therefore measure
    how well the clusters respect the semantic boundaries — a cluster
    bleeding across two classes costs IoU on both, whatever the model
    trained on top.

    `y_hist` holds one `[num_classes + 1]` label histogram per cluster
    (the last bin being 'void'), as produced by `GridSampling3D` at
    level 0 and propagated up the NAG by the partition transform.

    NB: those histograms count *input points* (`GridSampling3D` bins the
    labels of the points falling in each voxel), so every point of the
    tile weighs in once, except any dropped by the `pre_transform`.

    :return: the `[num_classes, num_classes]` confusion matrix, or None
        if `y_hist` is missing or malformed
    """
    if y_hist is None or y_hist.dim() != 2 or y_hist.shape[1] < num_classes:
        return None
    y_hist = y_hist.cpu()
    pred = y_hist[:, :num_classes].argmax(dim=1)
    cm = ConfusionMatrix(num_classes)
    cm.update(pred, y_hist)
    return cm.confmat.clone()


def tile_oracle_confusion_matrices(
        nag, num_classes, levels, level_names, instance_labels=None,
        instance_name=None, instance_level=None, num_instances=None):
    """Compute one oracle confusion matrix per exported clustering of a
    tile: the level-0 voxels (the upper bound imposed by voxelization
    alone, against which the coarser levels should be read), each
    exported partition level, and, if any, the instance clusters
    produced by `cluster_superpoints`.

    Returns an empty dict when the tile carries no semantic labels.
    """
    if getattr(nag[0], 'y', None) is None:
        return {}

    confmats = {}
    cm = oracle_confusion_matrix(nag[0].y, num_classes)
    if cm is not None:
        confmats['voxels (level 0)'] = cm

    for level in levels:
        cm = oracle_confusion_matrix(getattr(nag[level], 'y', None), num_classes)
        if cm is None:
            print(f"  metrics: no labels at level {level}, skipping")
            continue
        confmats[f"{level_names[level]} (level {level})"] = cm

    if instance_labels is not None and instance_labels.size > 0:
        # The instance clusters are groups of `instance_level`
        # superpoints, so their label histograms are the sum of the
        # superpoint ones
        y = nag[instance_level].y
        if y is not None:
            idx = torch.from_numpy(instance_labels.astype(np.int64))
            y_hist = scatter_sum(
                y.cpu(), idx, dim=0, dim_size=num_instances)
            cm = oracle_confusion_matrix(y_hist, num_classes)
            if cm is not None:
                confmats[f"{instance_name} (clustered level "
                         f"{instance_level})"] = cm

    return confmats


def format_confusion_matrix(confmat, class_names, compact=False):
    """Render an oracle confusion matrix as report lines: the mIoU/OA/
    mAcc summary, then the per-class IoU — one compact line for per-tile
    logging, a table with the per-class point support otherwise.

    Classes absent from the tile (no ground truth and no prediction) are
    marked 'n/a' and excluded from the mIoU, as in `ConfusionMatrix`.
    """
    # All-void input (e.g. an unlabeled cloud) would otherwise print a
    # wall of 'n/a' with a meaningless 0 mIoU
    if confmat.sum() == 0:
        return ["no annotated points (all labels are void)"]

    cm = ConfusionMatrix.from_confusion_matrix(confmat)
    iou, seen = cm.iou()
    iou, seen = iou.tolist(), seen.tolist()
    lines = [
        f"mIoU {float(cm.miou()):6.2f} | OA {float(cm.oa()):6.2f} | "
        f"mAcc {float(cm.macc()):6.2f}"]

    if compact:
        lines.append("  ".join(
            f"{n}:{v:.1f}" if s else f"{n}:n/a"
            for n, v, s in zip(class_names, iou, seen)))
        return lines

    # `ConfusionMatrix` rows are ground truth, columns predictions, so
    # the row sums give the number of annotated points per class
    support = confmat.sum(dim=1).tolist()
    lines.append(f"{'class':<24}{'IoU':>8}{'points':>14}")
    for n, v, s, c in zip(class_names, iou, seen, support):
        lines.append(
            f"{n:<24}{v:8.2f}{c:>14,}" if s
            else f"{n:<24}{'n/a':>8}{c:>14,}")
    return lines


class OracleReport:
    """Accumulate the partition-oracle confusion matrices of every tile,
    print them as they come and write the per-tile, per-file and overall
    per-class IoU to a text report.

    Confusion matrices are summed rather than the metrics averaged, so
    the per-file and overall figures are exactly what one would get by
    running the oracle on all the tiles at once.
    """

    def __init__(self, path, class_names, header_lines):
        self.path = Path(path)
        self.class_names = class_names
        self.lines = list(header_lines)
        self.file_confmats = {}
        self.total_confmats = {}
        self.num_files = 0
        self.num_tiles = 0

    @staticmethod
    def _accumulate(store, confmats):
        for name, cm in confmats.items():
            store[name] = store[name] + cm if name in store else cm.clone()

    def _emit(self, title, confmats, compact):
        block = [title]
        for name, cm in confmats.items():
            block.append(f"[{name}]")
            block += [
                f"  {l}"
                for l in format_confusion_matrix(cm, self.class_names, compact)]
        block.append("")
        print("\n".join(block))
        self.lines += block

    def add_tile(self, tile_label, confmats):
        """Report and accumulate the confusion matrices of one tile."""
        if not confmats:
            return
        self.num_tiles += 1
        self._accumulate(self.file_confmats, confmats)
        self._accumulate(self.total_confmats, confmats)
        self._emit(f"--- {tile_label} ---", confmats, compact=True)

    def start_file(self, file_label):
        self.file_confmats = {}
        self.lines.append(f"=== {file_label} ===")
        self.lines.append("")

    def end_file(self, file_label):
        """Report the metrics accumulated over all the tiles of one input
        file, then flush the report to disk so long runs keep a usable
        report even if interrupted.
        """
        if self.file_confmats:
            self.num_files += 1
            self._emit(
                f"=== {file_label}: all tiles ===", self.file_confmats,
                compact=False)
        self.file_confmats = {}
        self.flush()

    def finalize(self):
        """Report the metrics accumulated over all input files."""
        if not self.total_confmats:
            print("No semantic labels found in the inputs: no metrics written")
            return
        if self.num_files > 1:
            self._emit(
                f"=== ALL FILES ({self.num_files} files, {self.num_tiles} "
                f"tiles) ===", self.total_confmats, compact=False)
        self.flush()
        print(f"Metrics written to {self.path}")

    def flush(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'w') as f:
            f.write("\n".join(self.lines) + "\n")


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
        if name == "intensity":
            continue
        las.add_extra_dim(laspy.ExtraBytesParams(
            name=name,
            type=np.uint16,
            scales=np.array([scale]),
            offsets=np.array([vmin])))
        las[name] = values

    las.update_header()
    las.write(str(path))


def process_file(
        filepath, pre_transform, id2trainid, num_classes, args, report=None):
    filepath = Path(filepath)
    print(f"\n=== {filepath} ===")
    if report is not None:
        report.start_file(filepath.name)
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
        level_names = {}
        for level in args.levels:
            name = "cluster" if len(args.levels) == 1 \
                else f"cluster_level{level}"
            cluster_fields[name] = raw_to_level_index(nag, level)
            field_num_ids[name] = int(nag[level].num_nodes)
            level_names[level] = name

        n_inst = None
        sp_labels = None
        if args.cluster:
            sp_labels, n_inst = cluster_superpoints(
                nag, args.cluster_level, args.cluster_features,
                args.cluster_threshold, args.cluster_spatial_weight,
                args.cluster_min_size)
            raw_sp = raw_to_level_index(nag, args.cluster_level)
            cluster_fields[args.instance_field] = sp_labels[raw_sp]
            field_num_ids[args.instance_field] = n_inst

        # Oracle metrics of the clusterings exported for this tile. Done
        # before the ID offsetting below, which does not affect them
        tile_confmats = {}
        if report is not None:
            tile_confmats = tile_oracle_confusion_matrices(
                nag, num_classes, args.levels, level_names,
                instance_labels=sp_labels,
                instance_name=args.instance_field,
                instance_level=args.cluster_level,
                num_instances=n_inst)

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
                print(name)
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

        if report is not None:
            report.add_tile(
                f"{stem} tile {i + 1}/{num_tiles}", tile_confmats)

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

    if report is not None:
        report.end_file(filepath.name)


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
#   no_metrics             : do not compute the partition oracle metrics
#                            (per-class IoU, mIoU, OA, mAcc) nor write the
#                            '<config_name>_metrics.txt' report.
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
    "cluster_level": 0,
    "cluster_features": GEOF_DIMS,
    "cluster_threshold": 1.0,
    "cluster_spatial_weight": 0.3,
    "cluster_min_size": 100,
    "instance_field": "instance",
    "experiment": "semantic/dm_rails",
    "overrides": [],
    "no_geof": False,
    "no_metrics": False,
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
    # Used to name the metrics report after the config that produced it
    cfg["config_name"] = config_path.stem
    cfg["config_path"] = config_path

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
    args.print_nag_scores = True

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

    pre_transform, id2trainid, num_classes, class_names = load_pre_transform(
        args.experiment, args.overrides,
        full_pipeline=args.full_pre_transform)
    print("Loaded pre_transform:")
    for t in pre_transform.transforms:
        print(f"  - {t.__class__.__name__}")

    report = None
    if not args.no_metrics:
        report = OracleReport(
            args.output_dir / f"{args.config_name}_metrics.txt",
            class_names,
            ["Partition oracle metrics",
             f"config     : {args.config_path}",
             f"experiment : {args.experiment}",
             f"overrides  : {list(args.overrides)}",
             f"levels     : {list(args.levels)}"
             + (f", instances at level {args.cluster_level}"
                if args.cluster else ""),
             f"tiles/file : {2 ** args.steps} (steps={args.steps})",
             f"classes    : {len(class_names)} {class_names}",
             "",
             "Each cluster is assumed to predict the dominant label among "
             "its points",
             "(partition oracle = highest achievable performance with this "
             "partition).",
             "Every input point weighs in once. Per-tile scores are "
             "compact, per-file and",
             "overall scores are summed over the tiles' confusion "
             "matrices.",
             ""])

    for f in args.input:
        process_file(
            f, pre_transform, id2trainid, num_classes, args, report=report)

    if report is not None:
        report.finalize()


if __name__ == "__main__":
    main()
