from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .DGCNConv import DGCNConv


class DGCN_node_classification(torch.nn.Module):

    def __init__(self, num_features: int, hidden: int, label_dim: int, dropout: Optional[float] = 0.5,
                 improved: bool = False, cached: bool = False):
        super(DGCN_node_classification, self).__init__()
        self.dropout = dropout
        self.dgconv = DGCNConv(improved=improved, cached=cached)
        self.Conv = nn.Conv1d(hidden*3, label_dim, kernel_size=1)

        self.lin1 = torch.nn.Linear(num_features,    hidden,   bias=False)
        self.lin2 = torch.nn.Linear(hidden*3, hidden, bias=False)

        self.bias1 = nn.Parameter(torch.Tensor(1, hidden))
        self.bias2 = nn.Parameter(torch.Tensor(1, hidden))
        nn.init.zeros_(self.bias1)
        nn.init.zeros_(self.bias2)

    def reset_parameters(self):
        pass

    def forward(self, x: torch.FloatTensor, edge_index: torch.LongTensor,
                edge_in: torch.LongTensor, edge_out: torch.LongTensor,
                in_w: Optional[torch.FloatTensor] = None, out_w: Optional[torch.FloatTensor] = None) -> torch.FloatTensor:
        pass
