import torch 
import torch.nn as nn 
import math 
import matplotlib.pyplot as plt

class Param:
    vocab_size: int = 1000
    d_model: int = 512
    batch_size: int  = 16
    seq_len: int = 1000
    init_scale: float = 0.02

param = Param() # Initialize some parameters

class PositionEmbed(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param
        PE = torch.empty(self.param.seq_len,self.param.d_model) # Create an empty tensor for positional encodings
        pos = torch.arange(0,self.param.seq_len)[:,None] # Create a tensor of shape (seq_len, 1) with position indices
        dim = torch.arange(0,self.param.d_model,2) # Create a tensor of shape (d_model/2,) with even dimension indices
        denom = torch.exp(dim * (-math.log(10000) / self.param.d_model)) # Calculate the denominator for the sine and cosine functions
        PE[:,0::2] = torch.sin(denom * pos) # Apply sine to even dimensions
        PE[:,1::2] = torch.cos(denom * pos) # Apply cosine to odd dimensions
        self.register_buffer("PE", PE) # Register PE as a buffer so it is not updated during training but is saved with the model

    def forward(self,embedded):
        return embedded + self.PE # Simply add the positional encoding to the input embeddings. 
    