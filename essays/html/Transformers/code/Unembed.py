import torch
import torch.nn as nn

print('\n'*2)
class Param:
    h: int = 2
    vocab_size: int = 1000
    d_model: int = 512
    batch_size: int  = 16
    seq_len: int = 1000
    d_k: int = 64
    d_v: int = 64
    init_scale: float = 0.02
param = Param()

class Unembed(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param
        self.WU = nn.Parameter(torch.randn(self.param.d_model,self.param.vocab_size)*self.param.init_scale)
        self.bU = nn.Parameter(torch.ones(self.param.vocab_size))

    def forward(self,resid):
        logits = resid @ self.WU[None,:,:] + self.bU
        probs = logits.softmax(dim=-1)
        return logits,probs

