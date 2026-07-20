from typing import Optional, Union

import torch
import numpy as np


class Prob_Imbalance_Loss(torch.nn.Module):

    def __init__(self, F: Optional[Union[int, np.ndarray]] = None):
        super(Prob_Imbalance_Loss, self).__init__()
        if isinstance(F, int):
            self.sel = F
        elif F is not None:
            K = F.shape[0]
            self.sel = 0
            for i in range(K-1):
                for j in range(i+1, K):
                    if (F[i, j] + F[j, i]) > 0:
                        self.sel += 1

    def forward(self, P: torch.FloatTensor, A: Union[torch.FloatTensor, torch.sparse_coo_tensor],
                K: int, normalization: str = 'vol_sum', threshold: str = 'sort') -> torch.FloatTensor:
        pass
