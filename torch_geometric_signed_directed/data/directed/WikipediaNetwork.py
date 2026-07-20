from typing import Optional, Callable
import os.path as osp
from torch_geometric.utils import coalesce

import torch
import numpy as np
from torch_geometric.data import Data, InMemoryDataset, download_url


class WikipediaNetwork(InMemoryDataset):

    def __init__(self, root: str, name: str, transform: Optional[Callable] = None, pre_transform: Optional[Callable] = None):
        self.name = name.lower()
        assert self.name in ['chameleon', 'squirrel']
        self.url = ('https://raw.githubusercontent.com/graphdml-uiuc-jlu/'
                    'geom-gcn/f1fc0d14b3b019c562737240d06ec83b07d16a8f')
        super(WikipediaNetwork, self).__init__(root, transform, pre_transform)
        try:
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        except TypeError:
            self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_dir(self):
        pass

    @property
    def processed_dir(self):
        pass

    @property
    def raw_file_names(self):
        pass

    @property
    def processed_file_names(self):
        pass

    def download(self):
        pass

    def process(self):
        pass
