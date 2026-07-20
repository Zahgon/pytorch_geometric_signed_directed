import torch
from torch.nn.parameter import Parameter

from ..general.conv_base import Conv_Base


class DIMPA(torch.nn.Module):

    def __init__(self, hop: int,
                 fill_value: float = 0.5):
        super(DIMPA, self).__init__()
        self._hop = hop
        self._w_s = Parameter(torch.FloatTensor(hop + 1, 1))
        self._w_t = Parameter(torch.FloatTensor(hop + 1, 1))
        self.conv_layer = Conv_Base(fill_value)

        self._reset_parameters()

    def _reset_parameters(self):
        pass

    def forward(self, x_s: torch.FloatTensor, x_t: torch.FloatTensor,
                edge_index: torch.FloatTensor,
                edge_weight: torch.FloatTensor) -> torch.FloatTensor:
        pass
