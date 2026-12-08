import torch
import torch.nn as nn

print('\n'*2)
class Param:
    vocab_size: int = 1000
    d_model: int = 512
    batch_size: int  = 16
    seq_len: int = 1000
    
param = Param() # initialize some params

class LayerNorm(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param
        # scale parameter for layer normalization
        self.gamma = nn.Parameter(torch.ones(param.d_model)) # (d_model,) 
        # shift parameter for layer normalization
        self.beta = nn.Parameter(torch.zeros(param.d_model)) # (d_model,)

    def forward(self,x):
        # compute mean across the d_model for each position in the sequence
        mean = x.mean(-1, keepdim=True) # shape (batch_size, seq_len, 1) 
        # compute standard deviation across the d_model for each position in the sequence
        std = x.std(-1, keepdim=True) # shape (batch_size, seq_len, 1) 
        # normalize (with a small epsilon for numerical stability)
        normalized_x = (x - mean) / (std + 1e-5) # shape (batch_size, seq_len, 1) 
        # scale and shift the normalized input using the learnable parameters gamma and beta
        return self.gamma * normalized_x + self.beta 

