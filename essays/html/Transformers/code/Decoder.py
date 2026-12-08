from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from LayerNorm import LayerNorm
from Encoder import EncoderStack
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

class Decoder(nn.Module):
    def __init__(self,param,):
        super().__init__()
        self.param = param 
        self.attn = MultiHeadAttention(param) # multi-head self attention layer
        self.crs_attn = MultiHeadAttention(param) # multi-head cross attention layer
        self.ff = FeedForward(param) # feedforward layer
        self.ln1 = LayerNorm(param) # layer normalization after self attention
        self.ln2 = LayerNorm(param) # layer normalization after cross attention
        self.ln3 = LayerNorm(param) # layer normalization after feedforward

    def forward(self,resid,tgt_padding_mask,src_padding_mask,crs_input):
        x, self_attn = self.attn(resid,padding_mask=tgt_padding_mask)
        resid = self.ln1(resid + x)
        x, crs_attn = self.crs_attn(resid,padding_mask=src_padding_mask,causal_mask=False,crs_input=crs_input)
        resid = self.ln2(resid + x)
        x = self.ff(resid)
        return self.ln3(resid + x)

class DecoderStack(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param 
        # Create a stack of N decoder blocks using nn.ModuleList to hold the decoder layers
        # Each decoder is initialize with the same parameters
        self.decoders = nn.ModuleList([Decoder(self.param) for _ in range(self.param.N)])

    def forward(self,resid,tgt_padding_mask,src_padding_mask,crs_input):
        for dec in self.decoders:
            # The output of one encoder block becomes the input to the next encoder block.
            resid = dec(resid,tgt_padding_mask=tgt_padding_mask,src_padding_mask=src_padding_mask,crs_input=crs_input)
        return resid

