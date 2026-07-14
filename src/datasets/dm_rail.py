import laspy
import numpy as np

from typing import List

import torch

from src.data import Data
from src.datasets import BaseDataset
from src.datasets.dm_rail_config import *
from src.utils.color import to_float_rgb

__all__ = ["RAIL_DATA"]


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

    return data


class RAIL_DATA(BaseDataset):
    
    @property
    def class_names(self) -> List[str]:
        return CLASS_NAMES
    
    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)
    
    def read_single_raw_cloud(self, raw_cloud_path):
        return read_local_tile(raw_cloud_path,
                               semantic=True,
                               remap=True)

    def sanitized_read_single_raw_cloud(self, raw_cloud_path):
        # With xy/pc_tiling, `_process_single_cloud` re-reads the same
        # raw LAZ once per tile. Tiles of a given cloud are processed
        # consecutively, so a single-slot cache spares the redundant
        # reads. Safe because the tiling transforms `select` copies of
        # the data rather than mutating it
        if self.xy_tiling is None and self.pc_tiling is None:
            return super().sanitized_read_single_raw_cloud(raw_cloud_path)
        cached_path, cached_data = getattr(self, '_raw_read_cache', (None, None))
        if cached_path == raw_cloud_path:
            return cached_data
        # Free the previous cloud before reading the next one, to avoid
        # holding two full raw clouds in RAM at once
        self._raw_read_cache = (None, None)
        data = super().sanitized_read_single_raw_cloud(raw_cloud_path)
        self._raw_read_cache = (raw_cloud_path, data)
        return data

    def process(self, verbose=False):
        super().process(verbose=verbose)
        # Do not keep the last raw cloud pinned in RAM after preprocessing
        self._raw_read_cache = (None, None)

    @property
    def all_base_cloud_ids(self):
        return WINDOWS
    
    def id_to_relative_raw_path(self, id: str) -> str:
        """Given a cloud id as stored in `self.cloud_ids`, return the
        path (relative to `self.raw_dir`) of the corresponding raw
        cloud.
        """
        return self.id_to_base_id(id) + '.laz'
    
    def download_dataset(self):
        print('This (download_dataset) method should not be an abstract method')

    
