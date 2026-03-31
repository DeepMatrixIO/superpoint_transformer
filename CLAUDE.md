# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Superpoint Transformer (SPT)** is a research codebase implementing three related 3D point cloud segmentation models:

- **SPT** — Superpoint-based transformer for 3D semantic segmentation (ICCV'23)
- **SuperCluster** — Superpoint graph clustering for panoptic segmentation (3DV'24)
- **EZ-SP** — Fast GPU-based learnable partition variant of SPT (ICRA'26)

The framework uses **PyTorch Lightning** for training and **Hydra** for configuration management.

## Installation

```bash
# Creates a conda env named 'spt' and installs all dependencies
./install.sh

# Optional: include TorchSparse (needed for EZ-SP sparse CNN)
./install.sh with_torchsparse
```

Requirements: Linux, CUDA 11.8 or 12.1, 64GB RAM, conda.

## Common Commands

### Training
```bash
# Train SPT on S3DIS Fold 5
python src/train.py experiment=semantic/s3dis datamodule.fold=5

# Train SuperCluster on KITTI-360
python src/train.py experiment=panoptic/kitti360

# Train on 11G GPU (reduced memory)
python src/train.py experiment=semantic/s3dis_11g datamodule.fold=5

# Custom config composition
python src/train.py datamodule=dales model=nano-3 trainer.max_epochs=50
```

### EZ-SP (two-stage training)
```bash
# Stage 1: train the partition CNN
python src/train.py experiment=partition/s3dis_ezsp

# Stage 2: train the full model
python src/train.py experiment=semantic/s3dis_ezsp datamodule.pretrained_cnn_ckpt_path=<partition_ckpt>
```

### Evaluation
```bash
python src/eval.py experiment=semantic/s3dis datamodule.fold=5 ckpt_path=/path/to/checkpoint.ckpt
python src/eval.py experiment=panoptic/scannet ckpt_path=/path/to/checkpoint.ckpt
python src/eval.py experiment=semantic/dales_ezsp ckpt_path=<seg_ckpt> datamodule.pretrained_cnn_ckpt_path=<partition_ckpt>
```

### Tests
```bash
# Run all tests
pytest

# Run a single test file
pytest tests/test_train.py

# Run a single test
pytest tests/test_train.py::test_train_fast_dev_run

# Skip slow tests (marked with @pytest.mark.slow)
pytest -m "not slow"
```

## Architecture

### Core Data Structure: NAG (Nested Acyclic Graph)
`src/data/nag.py` — The central data structure. A `NAG` holds a list of `Data` objects representing a hierarchical partition of a point cloud:
- `nag[0]` — atomic level (raw voxels/points)
- `nag[1]` — first superpoint level (primary partition used for training)
- `nag[2+]` — coarser partition levels

`Data` (extends PyTorch Geometric's `Data`) carries node features, edge features, positions, and cluster assignments linking levels together.

### Model Pipeline
1. **Partitioning** (`src/transforms/partition.py`) — Input point cloud → hierarchical NAG via:
   - **CutPursuitPartition**: CPU-based, classic SPT approach using `pycut-pursuit`
   - **GreedyContourPriorPartition**: GPU-accelerated, learnable EZ-SP approach using `torch-graph-components`
2. **Backbone: SPT** (`src/models/components/spt.py`) — UNet-like architecture processing a NAG:
   - `PointStage`: processes level-0 points → features
   - `DownNFuseStage`: encodes each superpoint level with transformer self-attention
   - `UpNFuseStage`: decodes back to level-1 predictions
3. **Lightning Modules**:
   - `SemanticSegmentationModule` (`src/models/semantic.py`) — wraps SPT for semantic segmentation
   - `PanopticSegmentationModule` (`src/models/panoptic.py`) — wraps SPT + clustering head for panoptic segmentation

### Configuration System (Hydra)
All configs are in `configs/`. The main entry points are `configs/train.yaml` and `configs/eval.yaml`. Experiments are composed from sub-configs:
- `configs/experiment/semantic/` — semantic segmentation experiments per dataset
- `configs/experiment/panoptic/` — panoptic segmentation experiments
- `configs/experiment/partition/` — EZ-SP partition training
- `configs/model/` — model architecture configs
- `configs/datamodule/` — dataset and preprocessing configs

Hydra overrides work directly on the CLI: `python src/train.py trainer.max_epochs=50 model.dim=128`.

### Datasets
Datasets (`src/datasets/`) inherit from `torch_geometric.data.Dataset` and handle automated preprocessing. Raw data goes in `data/<dataset>/raw/`; preprocessed HDF5 files are cached in `data/<dataset>/processed/`. Supported: S3DIS, ScanNetV2, KITTI-360, DALES, and **DM Rail** (custom).

#### DM Rail Dataset
A custom railway LiDAR dataset with 11 semantic classes (Ground, Vegetation, Building, Pole, Bridge, OverheadInfra, RoadPavement, WhiteMarking, RailTrack, Fence, AnciliaryStruct). Input files are LAS/LAZ format with XYZ + intensity. Chunks are named `<station>_chunk_<N>` across stations Ashby, Medical, Lenox, Dunwoody, Avondale.
- Dataset class: `src/datasets/dm_rail.py` (`RAIL_DATA`)
- Datamodule: `src/datamodules/dm_rails.py` (`RAIL_DataDataModule`)
- Class/split config: `src/datasets/dm_rail_config.py`
- Hydra config: `configs/datamodule/semantic/dm_rails.yaml` (voxel=0.35m)

Training on DM Rail:
```bash
python src/train.py datamodule=semantic/dm_rails experiment=semantic/kitti360
```

Datamodules (`src/datamodules/`) wrap datasets as `LightningDataModule` with `predict_dataloader()` pointing to the test set by default.

### Transforms
`src/transforms/` contains all preprocessing and augmentation transforms. Transforms are applied as a pipeline at preprocessing time (heavy, cached) and at load time (lightweight, per-sample). The `NAG`-prefixed transforms operate on multi-level data.

### Logging
By default logs go to `logs/` and metrics are uploaded to Weights & Biases. Alternative loggers are in `configs/logger/`. The checkpoint path convention is `logs/train/runs/<run_dir>/checkpoints/last.ckpt`.

### Custom Inference on LAS/LAZ Files (`predict.py`)
`predict.py` runs SPT inference on a raw LAS/LAZ file (bypassing the normal dataset pipeline) and writes predictions back to a LAZ file.

```bash
python predict.py -f <input.laz> -o <output.laz> -c <checkpoint.ckpt>
```

Key details:
- Loads the KITTI-360 experiment config for transforms (hardcoded in `process_local_tile`).
- Reads XYZ + intensity from the LAZ file; applies `pre_transform` to produce a NAG.
- Computes a raw→voxel mapping via `compute_raw_to_voxel_index` (grid-cell hash over quantized coordinates) because the `sub` Cluster from GPU-chunked GridSampling3D can be corrupted on very large tiles.
- Writes predicted `classification` + geometric features (`linearity`, `verticality`, `planarity`, `scattering`, `elevation`) as extra dims to the output LAZ.
- The old version of this script is preserved as `predict_old.py`.

## Key Implementation Notes

- `pyrootutils` is used at the top of `src/train.py` and `src/eval.py` to set `PROJECT_ROOT` and add the repo root to `PYTHONPATH`. **Run these scripts from the repo root.**
- The `nano` model variant skips loading level-0 (atomic) data for memory efficiency; it's incompatible with `sampling_loss=True`.
- Predictions are natively superpoint-wise (level 1). Full-resolution or voxel-resolution outputs require a separate propagation step available via `predict_step()`.
- `src/__init__.py` exposes a `is_debug_enabled()` flag that triggers extra validation in `NAG.debug()` when set.
