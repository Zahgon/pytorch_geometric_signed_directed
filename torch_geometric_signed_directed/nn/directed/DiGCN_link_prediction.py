import torch
import torch.nn as nn
import torch.nn.functional as F

from .DiGCNConv import DiGCNConv


class DiGCN_link_prediction(torch.nn.Module):

    def __init__(self, num_features: int, hidden: int, label_dim: int, dropout: float = 0.5):
        super(DiGCN_link_prediction, self).__init__()
        self.conv1 = DiGCNConv(num_features, hidden)
        self.conv2 = DiGCNConv(hidden, hidden)
        self.dropout = dropout
        self.linear = nn.Linear(hidden*2, label_dim)
        self.reset_parameters()

    def reset_parameters(self):
        pass

    def forward(self, x: torch.FloatTensor, edge_index: torch.LongTensor,
                query_edges: torch.LongTensor, edge_weight: torch.FloatTensor = None) -> torch.FloatTensor:
        pass
