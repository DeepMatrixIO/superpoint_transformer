#!/usr/bin/env python3
"""Export recursive main-XY-axis tiles from a LAS/LAZ cloud.

Splits a (typically huge) LAS/LAZ cloud into ``2**steps`` tiles of equal
point counts, using the same recursive principal-XY-direction median
split as `SampleRecursiveMainXYAxisTiling` (i.e. the `pc_tiling`
mechanism of the datasets). Tiles are written as LAZ, numbered in the
exact lexicographic order `pc_tiling` would produce them.

XYZ coordinates are copied as raw LAS integers along with the source
header scale and offset, so they round-trip bit-exact. Tiles are
written as LAS 1.4 point format 6 (or 7 when RGB is exported), whose
classification field supports the full [0, 255] range (legacy formats
only support [0, 31]).

Memory: the whole input cloud is loaded in RAM. Expect a peak of
roughly 60-80 bytes per point (i.e. ~50-65 GB for an 800M-point cloud).

Example:
    python export_recursive_tiles_laz.py \
        --input downloads/Rail_Routes/Rail_Medical_Center_to_Dunwoody_utm.laz \
        --output-dir data/dm_rails/raw \
        --steps 5 \
        --prefix Medical_chunk \
        --include-intensity --include-semantic
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.data import Data
from src.transforms import SampleRecursiveMainXYAxisTiling


def compute_tile_indices(pos: torch.Tensor, steps: int) -> list:
    """Recursively split the cloud along its principal XY direction and
    return the point indices of each tile.

    Reuses `SampleRecursiveMainXYAxisTiling.compute_main_xy_direction`
    and replicates its median split, so the tiles are identical to what
    `pc_tiling=steps` would produce at preprocessing time. Working on
    index arrays (rather than `Data.select` copies) keeps memory low.

    :param pos: [N, 3] float tensor of (local) point coordinates
    :param steps: int, number of recursive split steps
    :return: list of 2**steps LongTensor index arrays, in the same
        lexicographic tile order as `SampleRecursiveMainXYAxisTiling`
    """
    tiles = []

    def _split(idx, s):
        if s == 0:
            tiles.append(idx)
            return
        v = SampleRecursiveMainXYAxisTiling.compute_main_xy_direction(
            Data(pos=pos[idx]))
        if v[0] < 0:
            v = -v
        proj = (pos[idx, :2] * v.view(1, -1)).sum(dim=1)
        mask = proj < proj.median()
        _split(idx[mask], s - 1)
        _split(idx[~mask], s - 1)

    _split(torch.arange(pos.shape[0]), steps)

    return tiles


def main():
    args = build_parser().parse_args()

    if args.steps < 0:
        raise ValueError("`--steps` must be >= 0.")
    if not args.input.exists():
        raise FileNotFoundError(f"Input file does not exist: {args.input}")

    import laspy

    print(f"Reading {args.input} ...")
    las = laspy.read(str(args.input))
    dims = set(las.point_format.dimension_names)
    num_points = len(las.points)
    print(f"Read {num_points} points")

    # Raw integer coordinates and source quantization. Copying these
    # verbatim to the tiles guarantees bit-exact coordinates
    X = np.asarray(las.X)
    Y = np.asarray(las.Y)
    Z = np.asarray(las.Z)
    scales = np.asarray(las.header.scales, dtype=np.float64)
    offsets = np.asarray(las.header.offsets, dtype=np.float64)

    # Local float32 coordinates, only used to compute the tiling
    pos = torch.stack([
        torch.from_numpy(
            (c - c.min()).astype(np.float32) * np.float32(s))
        for c, s in zip((X, Y, Z), scales)], dim=-1)

    print(f"Computing {2 ** args.steps} tiles (steps={args.steps}) ...")
    tiles = compute_tile_indices(pos, args.steps)
    del pos

    # Optional dimensions to carry over to the tiles
    export_rgb = args.include_rgb \
        and {"red", "green", "blue"}.issubset(dims)
    export_intensity = args.include_intensity and "intensity" in dims
    export_semantic = args.include_semantic and "classification" in dims
    intensity = np.asarray(las.intensity) if export_intensity else None
    classification = np.asarray(las.classification) if export_semantic else None
    rgb = tuple(np.asarray(las[k]) for k in ("red", "green", "blue")) \
        if export_rgb else None

    # LAS 1.4 point formats 6/7 support classification in [0, 255],
    # unlike legacy formats which are limited to [0, 31]
    point_format = 7 if export_rgb else 6

    args.output_dir.mkdir(parents=True, exist_ok=True)
    num_tiles = len(tiles)
    start = 1 if args.one_indexed else 0
    zero_pad = args.zero_pad if args.zero_pad is not None \
        else len(str(num_tiles - 1 + start))

    output_paths = []
    for i, idx in enumerate(tiles):
        # Preserve the original point order within each tile
        idx = np.sort(idx.numpy())

        header = laspy.LasHeader(version="1.4", point_format=point_format)
        if args.scale is not None:
            header.scales = np.full(3, args.scale, dtype=np.float64)
        else:
            header.scales = scales
        header.offsets = offsets

        tile = laspy.LasData(header)
        tile.points = laspy.ScaleAwarePointRecord.zeros(
            len(idx), header=header)
        if args.scale is None:
            # Same quantization as the source: copy raw integers
            tile.X = X[idx]
            tile.Y = Y[idx]
            tile.Z = Z[idx]
        else:
            # Re-quantize with the requested scale
            tile.x = X[idx] * scales[0] + offsets[0]
            tile.y = Y[idx] * scales[1] + offsets[1]
            tile.z = Z[idx] * scales[2] + offsets[2]
        if export_intensity:
            tile.intensity = intensity[idx]
        if export_semantic:
            tile.classification = classification[idx]
        if export_rgb:
            tile.red, tile.green, tile.blue = (c[idx] for c in rgb)
        tile.update_header()

        path = args.output_dir / \
            f"{args.prefix}_{i + start:0{zero_pad}d}.laz"
        tile.write(str(path))
        output_paths.append(path)
        print(f"[{i + 1}/{num_tiles}] {path} ({len(idx)} points)")

    total = sum(len(t) for t in tiles)
    assert total == num_points, \
        f"Tile point counts sum to {total}, expected {num_points}"
    print(f"Exported {num_tiles} tiles ({total} points) to {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Split a LAS/LAZ cloud with recursive main-XY-axis "
                    "tiling (same as `pc_tiling`) and export ordered "
                    "LAZ tiles."
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="Input LAS/LAZ file.")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--steps", required=True, type=int,
        help="Number of recursive split steps: 2**steps tiles are created.")
    parser.add_argument(
        "--prefix", default="tile", help="Output file prefix.")
    parser.add_argument(
        "--one-indexed", action="store_true",
        help="Use 1-based tile numbering (default: 0-based).")
    parser.add_argument(
        "--zero-pad", default=None, type=int,
        help="Digits for tile index padding (default: auto).")
    parser.add_argument(
        "--scale", default=None, type=float,
        help="LAS coordinate scale of the output tiles. Default: keep "
             "the source scale and offset (exact, recommended).")
    parser.add_argument(
        "--include-rgb", action="store_true",
        help="Export RGB if present (default: false).")
    parser.add_argument(
        "--include-intensity", action="store_true",
        help="Export intensity if present (default: false).")
    parser.add_argument(
        "--include-semantic", action="store_true",
        help="Export classification labels if present (default: false).")
    return parser


if __name__ == "__main__":
    main()
