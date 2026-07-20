from typing import Tuple

import torch
from torch.nn import Linear

from .DiGCNConv import DiGCNConv


class DiGCN_InceptionBlock(torch.nn.Module):

    def __init__(self, in_dim: int, out_dim: int):
        super(DiGCN_InceptionBlock, self).__init__()
        self.ln = Linear(in_dim, out_dim)
        self.conv1 = DiGCNConv(in_dim, out_dim)
        self.conv2 = DiGCNConv(in_dim, out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        pass

    def forward(self, x: torch.FloatTensor, edge_index: torch.LongTensor,
                edge_weight: torch.FloatTensor, edge_index2: torch.LongTensor,
                edge_weight2: torch.FloatTensor) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        pass
