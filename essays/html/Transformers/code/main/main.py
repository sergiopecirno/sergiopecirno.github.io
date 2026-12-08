import torch 
import torch.nn as nn 
from torch.utils.data import DataLoader 
from TranslationData import build_translation_datasets
import math
import matplotlib.pyplot as plt  
import numpy as np 

print('\n'*2)
train_dataset, test_dataset = build_translation_datasets(
    dataset_name="opus_books",
    lang_pair="en-es",
    src_lang="en",
    tgt_lang="es",
    max_len=32,
    max_vocab=10000,
    n_train=10000,
    n_test=1000
)
dataset = train_dataset
class Param:
    N: int = 3
    h: int = 4
    seq_len: int = dataset.seq_len
    d_k: int = 32
    d_v: int = d_k
    d_model: int = h * d_v
    d_ff: int = 4 * d_model
    init_scale: float = 0.02
    src_vocab_size: int = len(dataset.src_stoi)
    tgt_vocab_size: int = len(dataset.tgt_stoi)
    batch_size: int = 64
    iters = 20000
    lr: float = 3e-4
param = Param()
### *** Embedding *** ###
# Their is an embedding vector equal to the dimensionality of the model for each token in the vocabulary 
# such that: the embedding weights are vocab_size x d_model 
class Embed(nn.Module):
    def __init__(self, param, vocab_size):
        super().__init__()
        self.param = param
        self.WE = nn.Parameter(torch.randn(vocab_size, self.param.d_model) * self.param.init_scale)
    def forward(self, tokens):
        return self.WE[tokens] * math.sqrt(self.param.d_model)

class PosEmbed(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param
        PE = torch.empty(self.param.seq_len,self.param.d_model)
        pos = torch.arange(0,self.param.seq_len)[:,None]
        dim = torch.arange(0,self.param.d_model,2)
        denom = torch.exp(dim * (-math.log(10000) / self.param.d_model))
        PE[:,0::2] = torch.sin(denom * pos)
        PE[:,1::2] = torch.cos(denom * pos)
        self.register_buffer("PE",PE)

    def forward(self,embedded):
        return embedded + self.PE[None,:,:] 

class MultiHeadAttention(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param      
        # Q - Key - V weights shuold be n_heads x d_model x d_k
        self.WQ = nn.Parameter(torch.randn(self.param.h,self.param.d_model,self.param.d_k)*self.param.init_scale)
        self.bQ = nn.Parameter(torch.ones(self.param.h,self.param.d_k))
        self.WK = nn.Parameter(torch.randn(self.param.h,self.param.d_model,self.param.d_k)*self.param.init_scale)
        self.bK = nn.Parameter(torch.ones(self.param.h,self.param.d_k))
        self.WV = nn.Parameter(torch.randn(self.param.h,self.param.d_model,self.param.d_v)*self.param.init_scale)
        self.bV = nn.Parameter(torch.ones(self.param.h,self.param.d_v))
        # Output projection matrix - heads get concatenated (h x d_v)
        self.WO = nn.Parameter(torch.randn(self.param.h * self.param.d_v,self.param.d_model)*self.param.init_scale)
        self.bO = nn.Parameter(torch.ones(self.param.h,self.param.d_model))
    
    def forward(self,resid,padding_mask,enc_out=None,causal_mask=False):
        Q = resid[:,None,:,:] @ self.WQ[None,:,:,:] + self.bQ[None,:,None,:]
        if enc_out is not None:
            K = enc_out[:,None,:,:] @ self.WK[None,:,:,:] + self.bK[None,:,None,:]
            V = enc_out[:,None,:,:] @ self.WV[None,:,:,:] + self.bV[None,:,None,:]  
        else: 
            K = resid[:,None,:,:] @ self.WK[None,:,:,:] + self.bK[None,:,None,:]
            V = resid[:,None,:,:] @ self.WV[None,:,:,:] + self.bV[None,:,None,:]  

        scores = Q @ K.transpose(-2,-1) / math.sqrt(self.param.d_k)
        scores = torch.masked_fill(scores,padding_mask,-torch.inf) 
        if causal_mask: 
            mask = MultiHeadAttention.causal_mask(self)
            scores = torch.masked_fill(scores,mask,-torch.inf)
        attn_weights = torch.softmax(scores,dim=-1)
        z = attn_weights @ V  
        z = z.transpose(1,2).reshape(resid.shape[0], resid.shape[1], self.param.h * self.param.d_v)
        z = z @ self.WO + self.bO[None,None,:]
        return z, attn_weights
    
    @staticmethod 
    def padding_mask(tokens,pad_id):
        return (tokens == pad_id)[:,None,None,:]

    def causal_mask(self):
        mask = ~torch.tril(torch.ones((self.param.seq_len,self.param.seq_len))).bool()
        return mask 
    
class LayerNorm(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param 
        self.gamma = nn.Parameter(torch.ones(param.d_model)) 
        self.beta = nn.Parameter(torch.zeros(param.d_model))

    def forward(self,x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        normalized_x = (x - mean) / (std + 1e-5) 
        return self.gamma * normalized_x + self.beta

class FeedForward(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param 
        self.W1 = nn.Parameter(torch.randn(self.param.d_model,self.param.d_ff)*self.param.init_scale)
        self.b1 = nn.Parameter(torch.ones(self.param.d_ff)) 
        self.W2 = nn.Parameter(torch.randn(self.param.d_ff,self.param.d_model)*self.param.init_scale)
        self.b2 = nn.Parameter(torch.ones(self.param.d_model)) 

    def forward(self,resid):
        return (torch.relu( resid @ self.W1[None,:,:] + self.b1[None,None,:] ) @ self.W2[None,:,:] + self.b2[None,None,:])

class Encoder(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param 
        self.attn = MultiHeadAttention(self.param)
        self.ff = FeedForward(self.param)
        self.ln1 = LayerNorm(self.param)
        self.ln2 = LayerNorm(self.param)

    def forward(self,resid,src_padding_mask):
        x , _  = self.attn(resid,padding_mask=src_padding_mask)
        resid = self.ln1(resid+x)
        x = self.ff(resid)
        return self.ln2(resid+x) # Encoder output 
    
class EncoderStack(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param 
        self.enc_stack = nn.ModuleList([Encoder(param) for _ in range(self.param.N)])

    def forward(self,x,src_padding_mask):
        for enc in self.enc_stack:
            x = enc(x,src_padding_mask=src_padding_mask)
        return x 
    
class Decoder(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param 
        self.masked_attn = MultiHeadAttention(self.param)
        self.crss_attn = MultiHeadAttention(self.param)
        self.ff = FeedForward(self.param)
        self.ln1 = LayerNorm(self.param)
        self.ln2 = LayerNorm(self.param)
        self.ln3 = LayerNorm(self.param)

    def forward(self,resid,tgt_padding_mask,enc_out,src_padding_mask):
        x, attn_scores =  self.masked_attn(resid,padding_mask=tgt_padding_mask,causal_mask=True)
        resid = self.ln1(resid+x)
        x, _ = self.crss_attn(resid,padding_mask=src_padding_mask,enc_out=enc_out)
        resid = self.ln2(resid+x)
        x = self.ff(resid)
        return self.ln3(resid+x)

class DecoderStack(nn.Module):
    def __init__(self,param):
        super().__init__()
        self.param = param
        self.dec_stack = nn.ModuleList([Decoder(param) for _ in range(self.param.N)])

    def forward(self,x,tgt_padding_mask,enc_out,src_padding_mask):
        for dec in self.dec_stack:
            x = dec(x,tgt_padding_mask,enc_out,src_padding_mask)
        return x 

class Logits(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.param = param
        self.WU = nn.Parameter(torch.randn(self.param.d_model, self.param.tgt_vocab_size) * self.param.init_scale)
        self.bU = nn.Parameter(torch.ones(self.param.tgt_vocab_size))
    def forward(self, x):
        return x @ self.WU + self.bU

class Transformer(nn.Module):
    def __init__(self, param, dataset):
        super().__init__()
        self.param = param
        self.dataset = dataset
        self.src_emb = Embed(self.param, self.param.src_vocab_size)
        self.tgt_emb = Embed(self.param, self.param.tgt_vocab_size)
        self.pos = PosEmbed(self.param)
        self.enc = EncoderStack(self.param)
        self.dec = DecoderStack(self.param)
        self.logit = Logits(self.param)

    def forward(self,src_tokens,tgt_tokens):
        src_mask = MultiHeadAttention.padding_mask(src_tokens, self.dataset.src_pad_id)
        tgt_mask = MultiHeadAttention.padding_mask(tgt_tokens, self.dataset.tgt_pad_id)
        src_embedded = self.pos(self.src_emb(src_tokens))
        enc_out = self.enc(src_embedded, src_padding_mask=src_mask)
        tgt_embedded = self.pos(self.tgt_emb(tgt_tokens))
        dec_out = self.dec(tgt_embedded,tgt_padding_mask=tgt_mask,enc_out=enc_out,src_padding_mask=src_mask)
        logits = self.logit(dec_out)
        return logits 
    
    @torch.no_grad()
    def generate(self,src_tokens,max_new_tokens=None):
        self.eval()
        if max_new_tokens is None:
            max_new_tokens = self.param.seq_len
        if src_tokens.dim() == 1:
            src_tokens = src_tokens[None, :]
        batch_size = src_tokens.shape[0]
        # Encoder
        src_mask = MultiHeadAttention.padding_mask(src_tokens, self.dataset.src_pad_id)
        src_embedded = self.pos(self.src_emb(src_tokens))
        enc_out = self.enc(src_embedded, src_mask)
        tgt_tokens = torch.full(
            (batch_size, self.param.seq_len),
            fill_value=self.dataset.tgt_pad_id,
            dtype=torch.long,
            device=src_tokens.device
        )
        tgt_tokens[:, 0] = self.dataset.tgt_bos_id
        for t in range(1, self.param.seq_len):
            tgt_mask = MultiHeadAttention.padding_mask(tgt_tokens, self.dataset.tgt_pad_id)
            tgt_embedded = self.pos(self.tgt_emb(tgt_tokens))
            dec_out = self.dec(
                tgt_embedded,
                tgt_padding_mask=tgt_mask,
                enc_out=enc_out,
                src_padding_mask=src_mask
            )
            logits = self.logit(dec_out)
            # Predict token at current position from previous position
            next_token_logits = logits[:, t - 1, :]
            next_token = torch.argmax(next_token_logits, dim=-1)
            tgt_tokens[:, t] = next_token
            # Optional early stop if all examples produced <eos>
            if torch.all(next_token == self.dataset.tgt_eos_id):
                break
        self.train()
        return tgt_tokens
        
    def train_model(self):
        optimizer = torch.optim.Adam(self.parameters(),lr=self.param.lr)
        loss_fn = nn.CrossEntropyLoss(ignore_index=self.dataset.tgt_pad_id)
        losses = [] 
        self.train()
        for iteration in range(self.param.iters):
            loader = DataLoader(
                self.dataset,
                batch_size=param.batch_size,
                shuffle=True
            )
            batch = next(iter(loader))    
            src_tokens, tgt_tokens, labels = batch          
            logits = self.forward(src_tokens,tgt_tokens)
            loss = loss_fn(
                logits.reshape(-1, self.param.tgt_vocab_size),
                labels.reshape(-1)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
            # Evaluate model
            if iteration % 500 == 0:
                print("-" * 80)
                print(f"iteration {iteration}, loss = {loss.item():.4f}")
                test_translation(self, self.dataset, n_examples=1)

        return losses

def test_translation(model, dataset, n_examples=3):
    model.eval()
    for i in range(n_examples):
        src_tokens, tgt_tokens, labels = dataset[i]
        pred_tokens = model.generate(src_tokens)
        print("\nSRC English:")
        print(dataset.decode_src(src_tokens))
        print("\nTARGET Spanish:")
        print(dataset.decode_tgt(labels))
        print("\nPRED Spanish:")
        print(dataset.decode_tgt(pred_tokens[0]))
    model.train()
    
# transformer = Transformer(param,dataset)
