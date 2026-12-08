from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from LayerNorm import LayerNorm
import torch
import torch.nn as nn

class Param:
    N: int = 2 # number of encoder and decoder blocks
    h: int = 2
    vocab_size: int = 1000
    d_model: int = 512
    batch_size: int  = 16
    seq_len: int = 1000
    d_k: int = 64
    d_v: int = 64
    d_ff: int = 2048 # feedforward hidden dimension 
    init_scale: float = 0.02
param = Param() 

class Encoder(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param
        self.attn = MultiHeadAttention(param) # multi-head self attention layer
        self.ff = FeedForward(param) # feedforward layer
        self.ln1 = LayerNorm(param) # layer normalization after attention
        self.ln2 = LayerNorm(param) # layer normalization after feedforward

    def forward(self,resid,src_padding_mask): 
        x, attn = self.attn(resid,padding_mask=src_padding_mask,causal_mask=False)
        resid = self.ln1(resid + x) # LayerNorm1(add residual)
        x = self.ff(resid) # feed forward layer
        return self.ln2(resid + x) # LayerNorm2(add residual)

class EncoderStack(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param 
        # Create a stack of N encoder blocks using nn.ModuleList to hold the encoder layers. 
        # Each encoder is initialize with the same parameters 
        self.encoders = nn.ModuleList([Encoder(self.param) for _ in range(self.param.N)])

    def forward(self,resid,src_padding_mask):
        # The output of one encoder block becomes the input to the next encoder block.
        for enc in self.encoders:
                resid = enc(resid,src_padding_mask=src_padding_mask)
        return resid
    
resid = torch.randn(param.batch_size, param.seq_len, param.d_model) # random tensor input to encoder stack
# no padding mask for this test
encoder_stack = EncoderStack(param) # initialize encoder stack
encoder_out = encoder_stack(resid, src_padding_mask=None) # forward pass through encoder stack

print(f'Input shape: {resid.shape}') # should be (batch_size, seq_len, d_model
print(f'Encoder stack output shape: {encoder_out.shape}') # should be (batch_size, seq_len, d_model)