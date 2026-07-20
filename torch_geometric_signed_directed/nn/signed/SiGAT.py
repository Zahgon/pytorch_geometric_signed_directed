from collections import defaultdict
from typing import Tuple, List

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from torch_geometric.utils import add_self_loops

from torch_geometric_signed_directed.utils.signed import (create_spectral_features,
                                                          Link_Sign_Product_Loss)
class SiGAT(nn.Module):

    def __init__(
        self,
        node_num: int,
        edge_index_s,
        in_dim: int = 20,
        out_dim: int = 20,
        init_emb: torch.FloatTensor = None,
        init_emb_grad: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.node_num = node_num
        self.device = edge_index_s.device

        self.pos_edge_index = edge_index_s[edge_index_s[:, 2] > 0][:, :2].t()
        self.neg_edge_index = edge_index_s[edge_index_s[:, 2] < 0][:, :2].t()

        if init_emb is None:
            init_emb = create_spectral_features(
                pos_edge_index=self.pos_edge_index,
                neg_edge_index=self.neg_edge_index,
                node_num=self.node_num,
                dim=self.in_dim
            ).to(self.device)
        else:
            init_emb = init_emb

        self.x = nn.Parameter(init_emb, requires_grad=init_emb_grad)

        self.adj_lists = self.build_adj_lists(edge_index_s)
        self.edge_lists = [self.map_adj_to_edges(i) for i in self.adj_lists]

        self.aggs = []
        for i in range(len(self.adj_lists)):
            self.aggs.append(
                GATConv(in_channels=in_dim, out_channels=out_dim)
            )
            self.add_module('agg_{}'.format(i), self.aggs[-1])

        self.mlp_layer = nn.Sequential(
            nn.Linear(out_dim *
                      (len(self.adj_lists) + 1), out_dim),
            nn.Tanh(),
            nn.Linear(out_dim, out_dim)
        )

        self.lsp_loss = Link_Sign_Product_Loss()
        self.reset_parameters()

    def reset_parameters(self):
        pass

    def map_adj_to_edges(self, adj_list: List) -> torch.LongTensor:
        pass

    def get_tri_features(self, u: int, v: int, r_edgelist: List) -> Tuple[int, int, int, int, int,
                                                                           int, int, int, int, int, int, int, int, int, int, int]:
        pass

    def build_adj_lists(self, edge_index_s: torch.LongTensor) -> List:
        pass

    def forward(self) -> torch.FloatTensor:
        pass

    def loss(self) -> torch.FloatTensor:
        pass
