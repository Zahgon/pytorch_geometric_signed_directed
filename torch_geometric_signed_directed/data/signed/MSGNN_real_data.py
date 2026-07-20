from typing import Optional, Callable, Tuple

import torch
import numpy as np
import scipy.sparse as sp
from torch_geometric.data import Data, InMemoryDataset, download_url


class MSGNN_real_data(InMemoryDataset):

    def __init__(self, name: str, root: str, transform: Optional[Callable] = None, 
    pre_transform: Optional[Callable] = None, sparsify_level: float=1):
        self.name = name
        self.url = self._generate_url(name)
        self.sparsify_level = sparsify_level
        super().__init__(root, transform, pre_transform)
        try:
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        except TypeError:
            self.data, self.slices = torch.load(self.processed_paths[0])

    def _generate_url(self, name: str) -> Tuple:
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
