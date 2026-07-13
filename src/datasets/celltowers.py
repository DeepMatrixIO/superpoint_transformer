import laspy
import numpy as np

from typing import List

import torch

from src.data import Data
from src.datasets import BaseDataset
from src.datasets.celltowers_config import *
from src.utils.color import to_float_rgb

__all__ = ["CELLTOWERS", "MiniCELLTOWERS"]


def read_local_tile(
        filepath, 
        xyz=True, 
        rgb=False, 
        intensity=False, 
        semantic=True, 
        instance=False,
        remap=False, 
        max_intensity=None):
    """
        Read a Celltowers tile saved as LAS.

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


class CELLTOWERS(BaseDataset):
    
    @property
    def class_names(self) -> List[str]:
        return CLASS_NAMES
    
    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)
    
    def read_single_raw_cloud(self, raw_cloud_path):
        return read_local_tile(
            raw_cloud_path,
            semantic=True,
            rgb=True,
            remap=True)

    def check_cloud_ids(self) -> None:
        """Val and test may list the same windows (preprocessed separately)."""
        train = set(self.all_cloud_ids['train'])
        val = set(self.all_cloud_ids['val'])
        test = set(self.all_cloud_ids['test'])
        assert len(train.intersection(val)) == 0, \
            "Cloud ids must be unique across 'train' and 'val'"
        assert len(train.intersection(test)) == 0, \
            "Cloud ids must be unique across 'train' and 'test'"

    @property
    def all_base_cloud_ids(self):
        return WINDOWS
    
    def id_to_relative_raw_path(self, id: str) -> str:
        """Given a cloud id as stored in `self.cloud_ids`, return the
        path (relative to `self.raw_dir`) of the corresponding raw
        cloud.
        """
        return self.id_to_base_id(id) + '.las'
    
    def download_dataset(self):
        print('This (download_dataset) method should not be an abstract method')


########################################################################
#                            MiniCELLTOWERS                            #
########################################################################

class MiniCELLTOWERS(CELLTOWERS):
    """A mini version of CELLTOWERS with only a few windows for
    experimentation.
    """
    _NUM_MINI = 2

    @property
    def all_cloud_ids(self) -> List[str]:
        return {k: v[:self._NUM_MINI] for k, v in super().all_cloud_ids.items()}

    @property
    def data_subdir_name(self) -> str:
        return self.__class__.__bases__[0].__name__.lower()

    def process(self) -> None:
        super().process()

    def download(self) -> None:
        super().download()

    
