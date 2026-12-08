from Embedding import Embedding
from PositionalEncoding import PositionEmbed
from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from LayerNorm import LayerNorm
from Encoder import EncoderStack
from Decoder import DecoderStack
from Unembed import Unembed
from TranslationData import build_translation_datasets
from torch.utils.data import DataLoader
import torch
import torch.nn as nn

train_dataset, test_dataset = build_translation_datasets(
    dataset_name="opus_books",
    lang_pair="en-es",
    src_lang="en",
    tgt_lang="es",
    max_len=1000,
    max_vocab=10000,
    n_train=10000,
    n_test=1000
)
dataset = train_dataset

class Param:
    N: int = 2 # number of encoder and decoder blocks
    h: int = 2 # number of attention heads
    vocab_size: int = 10000 #same for source and target language for simplicity 
    d_model: int = 512 # dimensionality of model (input and output of each sublayer)
    batch_size: int  = 16 # batch size for training
    seq_len: int = 1000 # maximum sequence length (for padding and positional encoding)
    d_k: int = 64 # dimensionality of keys and queries in multi-head attention
    d_v: int = 64 # dimensionality of values in multi-head attention
    d_ff: int = 2048 # feedforward hidden dimension 
    lr: float = 1e-4 # learning rate for training 
    iters: int = 2000 # number of training iterations
    init_scale: float = 0.02 # scale for initializing weights

param = Param()

class Transformer(nn.Module):
    def __init__(self, param, dataset=None):
        super().__init__()
        self.param = param 
        self.dataset = dataset 
        self.src_embedding = Embedding(param) # Initiliaze src embedding 
        self.tgt_embedding = Embedding(param) # Initialize tgt embedding
        self.pos_embedding = PositionEmbed(param) # Initialize positional embedding 
        self.encoder_stack = EncoderStack(param) # Initialize encoder stack (N encoder blocks)
        self.decoder_stack = DecoderStack(param) # Initialize decoder stack (N decoder blocks)
        self.unembed = Unembed(param) # Initialize unembedding layer

    # build the forward pass through the model     
    def forward(self,src_tokens,tgt_tokens):
        # create src & tgt padding mask
        src_pad_id = self.dataset.src_stoi["<pad>"]
        tgt_pad_id = self.dataset.tgt_stoi["<pad>"]
        src_padding_mask = MultiHeadAttention.padding_mask(src_tokens, src_pad_id)
        tgt_padding_mask = MultiHeadAttention.padding_mask(tgt_tokens, tgt_pad_id)
        # embed source tokens and add positional encoding
        src_embedded = self.pos_embedding(self.src_embedding(src_tokens)) 
        # embed target tokens and add positional encoding
        tgt_embedded = self.pos_embedding(self.tgt_embedding(tgt_tokens)) 
        # pass source embeddings through encoder stack
        enc_out = self.encoder_stack(src_embedded, src_padding_mask) #
        # pass target embeddings and encoder output through decoder stack
        dec_out = self.decoder_stack(tgt_embedded, tgt_padding_mask=tgt_padding_mask,src_padding_mask=src_padding_mask,crs_input=enc_out)
        # unembed decoder output to get logits for each token in vocab 
        logits,_ = self.unembed(dec_out) 
        return logits
    
    # build the training loop 
    def train_model(self):
        loss_fn = nn.CrossEntropyLoss(ignore_index=self.dataset.tgt_stoi["<pad>"]) # ignore padding tokens in loss calculation
        # Vaswani et al., use the Adam Optimizer with a variable learning rate 
        # this is just a fixed learning rate 
        optimizer = torch.optim.Adam(self.parameters(), lr=self.param.lr)
        ### Fake news for testing 
        src_tokens = torch.randint(0, self.param.vocab_size, (self.param.batch_size, self.param.seq_len)).long() # shape (batch_size, seq_len)
        tgt_tokens = torch.randint(0, self.param.vocab_size, (self.param.batch_size, self.param.seq_len)).long() # shape (batch_size, seq_len)
        labels = torch.randint(0, self.param.vocab_size, (self.param.batch_size, self.param.seq_len)).long() # shape (batch_size, seq_len)
        self.train() # set model to training mode
        for iter in range(self.param.iters):
            logits = self.forward(src_tokens, tgt_tokens) # logits shape: (batch_size, seq_len, vocab_size)
            # Compute the loss - need to reshape logits and labels to be (batch_size * seq_len, vocab_size) and (batch_size * seq_len)
            loss = loss_fn(
                logits.reshape(-1, logits.size(-1)), # reshape logits to (batch_size * seq_len, vocab_size)
                labels.reshape(-1)
            )
            optimizer.zero_grad() # zero out gradients before backward pass
            loss.backward() # backprop for gradients
            optimizer.step() # update weights with optimizer step
            if iter % 100 == 0:
                print(f"Iteration {iter}, Loss: {loss.item()}")

transformer = Transformer(param, dataset)
transformer.train_model()

