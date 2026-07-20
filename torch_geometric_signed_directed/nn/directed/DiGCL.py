import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class DiGCL_Encoder(torch.nn.Module):

    def __init__(self, in_channels: int, out_channels: int, activation: str,
                 num_layers: int = 2):
        super(DiGCL_Encoder, self).__init__()

        assert num_layers >= 2
        self._num_layers = num_layers
        self.conv = [GCNConv(in_channels, 2 * out_channels)]
        for _ in range(1, num_layers-1):
            self.conv.append(GCNConv(2 * out_channels, 2 * out_channels))
        self.conv.append(GCNConv(2 * out_channels, out_channels))
        self.conv = nn.ModuleList(self.conv)

        self.activation = ({'relu': F.relu, 'prelu': nn.PReLU(), 'rrelu': nn.RReLU()})[
            activation]

    def reset_parameters(self):
        pass

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor = None):
        pass


class DiGCL(torch.nn.Module):

    def __init__(self, in_channels: int, activation: str,
                 num_hidden: int, num_proj_hidden: int,
                 tau: float, num_layers: int):
        super(DiGCL, self).__init__()
        self.encoder = DiGCL_Encoder(
            in_channels, num_hidden, activation, num_layers)
        self.tau: float = tau

        self.fc1 = torch.nn.Linear(num_hidden, num_proj_hidden)
        self.fc2 = torch.nn.Linear(num_proj_hidden, num_hidden)

    def reset_parameters(self):
        pass

    def forward(self, x: torch.Tensor,
                edge_index: torch.Tensor, edge_weight: torch.Tensor = None) -> torch.Tensor:
        pass

    def projection(self, z: torch.Tensor) -> torch.Tensor:
        pass

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        pass

    def semi_loss(self, z1: torch.Tensor, z2: torch.Tensor):
        pass

    def batched_semi_loss(self, z1: torch.Tensor, z2: torch.Tensor,
                          batch_size: int):
        pass

    def loss(self, z1: torch.Tensor, z2: torch.Tensor,
             mean: bool = True, batch_size: int = 0):
        pass
