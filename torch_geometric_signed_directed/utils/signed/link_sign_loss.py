import torch
import scipy.sparse as sp
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import (negative_sampling,
                                   structured_negative_sampling)



class Sign_Triangle_Loss(nn.Module):
    def __init__(self, 
                emb_dim: int,
                edge_weight: sp.csc_matrix
        ) -> None:
        super().__init__()
        self.lin = nn.Linear(emb_dim * 2, 1)
        self.edge_weight = edge_weight
    
    def forward(
        self,
        z: torch.Tensor,
        pos_edge_index: torch.LongTensor,
        neg_edge_index: torch.LongTensor
    ) -> torch.Tensor:
        pass


class Sign_Direction_Loss(nn.Module):

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.score_function1 = nn.Sequential(
            nn.Linear(emb_dim, 1),
            nn.Sigmoid()
        )

        self.score_function2 = nn.Sequential(
            nn.Linear(emb_dim, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        z: torch.Tensor,
        pos_edge_index: torch.LongTensor,
        neg_edge_index: torch.LongTensor
    ) -> torch.Tensor:
        pass



class Sign_Product_Entropy_Loss(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        z: torch.Tensor,
        pos_edge_index: torch.LongTensor,
        neg_edge_index: torch.LongTensor
    ) -> torch.Tensor:
        pass



class Link_Sign_Product_Loss(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        z: torch.Tensor,
        pos_edge_index: torch.LongTensor,
        neg_edge_index: torch.LongTensor
    ) -> torch.Tensor:
        pass



class Link_Sign_Entropy_Loss(nn.Module):

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(2 * emb_dim, 3)
        self.reset_parameters()

    def reset_parameters(self):
        pass

    def discriminate(
        self,
        z: torch.Tensor,
        edge_index: torch.LongTensor
    ) -> torch.FloatTensor:
        pass

    def forward(
        self,
        z: torch.Tensor,
        pos_edge_index: torch.LongTensor,
        neg_edge_index: torch.LongTensor
    ) -> torch.Tensor:
        pass


class Sign_Structure_Loss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        z: torch.Tensor,
        pos_edge_index: torch.LongTensor,
        neg_edge_index: torch.LongTensor
    ) -> torch.Tensor:
        pass

    def pos_embedding_loss(
        self,
        z: torch.Tensor,
        pos_edge_index: torch.LongTensor
    ) -> torch.Tensor:
        pass

    def neg_embedding_loss(
        self,
        z: torch.Tensor,
        neg_edge_index: torch.LongTensor
    ) -> torch.Tensor:
        pass
