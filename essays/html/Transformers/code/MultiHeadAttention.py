import torch 
import torch.nn as nn
import math 
import matplotlib.pyplot as plt
import numpy as np 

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

class MultiHeadAttention(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param
        # initialize the weight and bias parameters for the query, key, value, and output projections
        self.WQ = nn.Parameter(torch.randn(self.param.h,self.param.d_model,self.param.d_k)*self.param.init_scale) # shape (h, d_model, d_k)
        self.bQ = nn.Parameter(torch.ones(self.param.h,self.param.d_k)) # shape (h, d_k)
        self.WK = nn.Parameter(torch.randn(self.param.h,self.param.d_model,self.param.d_k)*self.param.init_scale) # shape (h, d_model, d_k)
        self.bK = nn.Parameter(torch.ones(self.param.h,self.param.d_k)) # shape (h, d_k)
        self.WV = nn.Parameter(torch.randn(self.param.h,self.param.d_model,self.param.d_v)*self.param.init_scale) # shape (h, d_model, d_v)
        self.bV = nn.Parameter(torch.ones(self.param.h,self.param.d_v)) # shape (h, d_v)
        self.WO = nn.Parameter(torch.randn(self.param.h * self.param.d_v,self.param.d_model)*self.param.init_scale) # shape (h * d_v, d_model) 
        self.bO = nn.Parameter(torch.ones(self.param.d_model)) # output projection bias # shape (h, d_model)

    def forward(self,resid,padding_mask=None,causal_mask = False,crs_input=None):
        Q = resid[:,None,:,:] @ self.WQ[None,:,:,:] + self.bQ[None,:,None,:] # shape (batch_size, h, seq_len, d_k)
        if crs_input is not None:
            K = crs_input[:,None,:,:] @ self.WK[None,:,:,:] + self.bK[None,:,None,:] # shape (batch_size, h, seq_len, d_k)
            V = crs_input[:,None,:,:] @ self.WV[None,:,:,:] + self.bV[None,:,None,:] # shape (batch_size, h, seq_len, d_v)
        else:
            K = resid[:,None,:,:] @ self.WK[None,:,:,:] + self.bK[None,:,None,:] # shape (batch_size, h, seq_len, d_k)
            V = resid[:,None,:,:] @ self.WV[None,:,:,:] + self.bV[None,:,None,:] # shape (batch_size, h, seq_len, d_v)
        attn = Q @ K.transpose(-2,-1) / math.sqrt(self.param.d_k) # shape (batch_size, h, seq_len, seq_len)
        if padding_mask is not None:
            attn = torch.masked_fill(attn, padding_mask, -torch.inf)
        if causal_mask: # apply causal mask to attention scores
            mask = MultiHeadAttention.causal_mask(self) # shape (1, 1, seq_len, seq_len)
            attn = torch.masked_fill(attn,mask,-torch.inf)
        attn = attn.softmax(dim=-1) # apply softmax to attention scores to get attention weights **After applying masks
        out = attn @ V # shape (batch_size, h, seq_len, d_v)
        # concatenate the outputs of the attention heads and apply the output projection
        concatenated = out.transpose(1,2).reshape(resid.shape[0], resid.shape[1], self.param.h * self.param.d_v)
        out = concatenated @ self.WO + self.bO[None,None,:]
        return out, attn # return attn head outputs 
    
    @staticmethod 
    def padding_mask(tokens,pad_id):
        mask = (tokens==pad_id)[:,None,None,:] # broadcast across each column in each head 
        return mask 
    
    def causal_mask(self):
        mask = ~torch.tril(torch.ones((self.param.seq_len,self.param.seq_len))).bool() # shape (seq_len, seq_len)
        return mask 

