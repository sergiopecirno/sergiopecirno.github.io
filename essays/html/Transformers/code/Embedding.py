import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import math

print('\n' * 2)

class Param:
    vocab_size: int = 1000
    d_model: int = 512
    batch_size: int  = 16
    seq_len: int = 1000
    init_scale: float = 0.02

param = Param() # Initialize some parameters

class Embedding(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.param = param
        self.WE = nn.Parameter(torch.randn(self.param.vocab_size, self.param.d_model))

    def forward(self, tokens):
        return self.WE[tokens] * math.sqrt(self.param.d_model) # Scale the embeddings by sqrt(d_model)

