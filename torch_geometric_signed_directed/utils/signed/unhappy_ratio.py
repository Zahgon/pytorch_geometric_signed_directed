import torch
import scipy.sparse as sp

from ..general.scipy_sparse_to_torch_sparse import scipy_sparse_to_torch_sparse


class Unhappy_Ratio(torch.nn.Module):

    def __init__(self, A_p: sp.spmatrix, A_n: sp.spmatrix):
        super(Unhappy_Ratio, self).__init__()
        D_p = sp.diags(A_p.transpose().sum(
            axis=0).tolist(), [0]).tocsc()
        mat = D_p - (A_p - A_n)
        self.mat = scipy_sparse_to_torch_sparse(mat)
        self.num_edges = len((A_p - A_n).nonzero()[0])

    def forward(self, prob: torch.FloatTensor) -> torch.Tensor:
        pass
