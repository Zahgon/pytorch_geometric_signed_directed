import torch
import torch.nn.functional as F

from .DiGCNConv import DiGCNConv


class DiGCN_node_classification(torch.nn.Module):

    def __init__(self, num_features: int, hidden: int, label_dim: int, dropout: float = 0.5):
        super(DiGCN_node_classification, self).__init__()
        self.conv1 = DiGCNConv(num_features, hidden)
        self.conv2 = DiGCNConv(hidden, label_dim)
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self):
        pass

    def forward(self, x: torch.FloatTensor, edge_index: torch.LongTensor,
                edge_weight: torch.FloatTensor = None) -> torch.FloatTensor:
        pass
