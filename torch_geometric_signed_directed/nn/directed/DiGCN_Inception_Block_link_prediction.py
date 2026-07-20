from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .DiGCN_Inception_Block import DiGCN_InceptionBlock as InceptionBlock


class DiGCN_Inception_Block_link_prediction(torch.nn.Module):

    def __init__(self, num_features: int, hidden: int, label_dim: int, dropout: float = 0.5):
        super(DiGCN_Inception_Block_link_prediction, self).__init__()
        self.ib1 = InceptionBlock(num_features, hidden)
        self.ib2 = InceptionBlock(hidden, hidden)
        self.ib3 = InceptionBlock(hidden, hidden)
        self.linear = nn.Linear(hidden*2, label_dim)
        self._dropout = dropout
        self.reset_parameters()

    def reset_parameters(self):
        pass

    def forward(self, features: torch.FloatTensor,
                edge_index_tuple: Tuple[torch.LongTensor, torch.LongTensor],
                query_edges: torch.LongTensor,
                edge_weight_tuple: Tuple[torch.FloatTensor, torch.FloatTensor]) -> torch.FloatTensor:
        pass
