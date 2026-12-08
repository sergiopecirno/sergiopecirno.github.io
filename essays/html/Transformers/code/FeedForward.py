import torch
import torch.nn as nn
import math

class Param:
    h: int = 2
    vocab_size: int = 1000
    d_model: int = 512
    batch_size: int  = 16
    seq_len: int = 1000
    d_k: int = 64
    d_v: int = 64
    d_ff: int = 2048 # feedforward hidden dimension 
    init_scale: float = 0.02

param = Param() # initialize some params

class FeedForward(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param
        # Initialize hidden layers weights and biases for the feedforward network
        self.WH = nn.Parameter(torch.randn(self.param.d_model,self.param.d_ff)*self.param.init_scale) # shape (d_model, d_ff)
        self.bH = nn.Parameter(torch.ones(self.param.d_ff)) # shape (d_ff,)
        # initialize output projection weights and biases for the feedforward network
        self.WO = nn.Parameter(torch.randn(self.param.d_ff,self.param.d_model)*self.param.init_scale) # shape (d_ff, d_model)   
        self.bO = nn.Parameter(torch.ones(self.param.d_model)) # shape (d_model,)

    def forward(self,resid):
        return torch.relu(resid @ self.WH + self.bH) @ self.WO + self.bO
    
