import torch
import torch.nn as nn
from torch.nn import functional as F
import math

import os
import csv

import datetime

# path to where model's weights are stored
SAVE_PATH = "nanogpt_lra_grokking_mps_compatible250110_larger_latent.pth"
# path to the log file for stat
LOG_PATH = "nanogpt_lra_grokking_mps_compatible250110_larger_latent_training_log.csv"

# hyperparameters
batch_size = 512 # how many independent sequences will we process in parallel
block_size = 4 # what is the maximum context length for predictions
max_iters = 8000#1000000 + 2000 #5000
eval_interval = 500
learning_rate = 1e-3
#device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
eval_iters = 200
n_embd = 128 # size of vector chars are embedded as
num_attention_heads=[4,4] # num of attention heads for each block

warmup_updates = 10

# The specific index (0 <= target_token_idx < block_size) to train on
target_token_idx = 3
# --------------------------

torch.manual_seed(1337)

#with open('input.txt', 'r', encoding='utf-8') as f:
#    text = f.read()

#chars = sorted(list(set(text)))
#vocab_size = len(chars)
#stoi = {ch: i for i, ch in enumerate(chars)}
#itos = {i: ch for i, ch in enumerate(chars)}
#encode = lambda s: [stoi[c] for c in s]
#decode = lambda l: "".join([itos[i] for i in l])
#
## encode entire dataset and store into torch.Tensor
#data = torch.tensor(encode(text), dtype=torch.long)
#n = int(0.9 * len(data))
#train_data = data[:n]
#val_data = data[n:]

## dataloader that gets batch of inputs and targets
#def get_batch(split):
#    data = train_data if split=='train' else val_data
#    ix = torch.randint(low=0, high=len(data)-block_size, size=(batch_size,))
#    x = torch.stack([ data[i: i+block_size] for i in ix ])
#    y = torch.stack([ data[i+1: i+block_size+1] for i in ix ])
#
#    # # FIX: Move the batches to the correct device (MPS/CUDA)
#    #x, y = x.to(device), y.to(device)
#    
#    # x, y: (batch_size, block_size)
#    return x, y

def division_mod_p_data(p):
    """
    x◦y = x/y (mod p) for 0 ≤ x < p, 0 < y < p
    """
    x = torch.arange(p)
    y = torch.arange(1, p)
    x, y = torch.cartesian_prod(x, y).T

    # torch.ones_like(x) creates ones tensor with same size as x
    eq = torch.ones_like(x) * p
    op = torch.ones_like(x) * (p+1)

    # CORRECTION: Calculate modular inverse of y using Fermat's Little Theorem
    # y^(p-2) mod p is the modular inverse
    # Use Python's pow(base, exp, mod) to avoid integer overflow
    # We convert the tensor to a list, compute, and convert back.
    y_inv_list = [pow(int(val), p-2, p) for val in y]
    y_inv = torch.tensor(y_inv_list)

    result = (x * y_inv) % p

    # "All of our experiments used a small transformer trained on datasets of
    # equations of the form a◦b = c, where each of “a”, “◦”, “b”, “=”, and “c”
    # is a seperate token"
    return torch.stack([x, op, y, eq, result]).T

vocab_size = 97+2

# each row of data is an equation to train
data = division_mod_p_data(p=97) # (B=97*96, T=5)
# torch.randperm(n): return a tensor of random permutation of 0 ~ n-1
train_idx, valid_idx = torch.randperm(data.shape[0]).split(data.shape[0] // 2)
# use train_idx as indices for shuffled chosen rows of data
train_data, val_data = data[train_idx, :], data[valid_idx, :] # (B=97*96//2, T=5)


def get_batch(split):
    data = train_data if split=='train' else val_data # (B=97*96//2, T=5)
    # first batch_size many permutation of indices for shuffling 0 ~ data.shape[0]-1
    idx = torch.randperm(data.shape[0])[:batch_size]
    # shuffled batch_size many data according to random indices permutation
    data = data[idx, :] # (B=batch_size, T=5)
    x = data[:, 0:4]
    y = data[:, 1:5] # we train only on the last token anyways
                    # last token is the solution to the equation

    return x, y # (B=batch_size, T=4)



#@torch.no_grad()
#def estimate_loss():
#    out = {}
#    model.eval()
#    for split in ['train', 'val']:
#        losses = torch.zeros(eval_iters)
#        for k in range(eval_iters):
#            X, Y = get_batch(split) # (batch_size, block_size)
#
#            # MOVE TO GPU HERE (Just-in-time for inference)
#            X, Y = X.to(device), Y.to(device)
#
#            # logits, loss = model(X, Y)
#            logits, loss = m(X, Y)
#
#            losses[k] = loss.item()
#        out[split] = losses.mean()
#    model.train()
#    return out

#@torch.no_grad()
#def estimate_stats():
#    out = {}
#    model.eval()
#    for split in ['train', 'val']:
#        losses = torch.zeros(eval_iters)
#        accuracies = torch.zeros(eval_iters)
#        for k in range(eval_iters):
#            X, Y = get_batch(split) # (batch_size, block_size)
#
#            # MOVE TO GPU HERE (Just-in-time for inference)
#            X, Y = X.to(device), Y.to(device) # (B,T)
#
#            # logits, loss = model(X, Y)
#            logits, loss = m(X, Y)  # (B,T,C), (1)
#
#            # logits: (B*T,vocab_size)
#            # Find the token with highest score
#            predictions = torch.argmax(logits, dim=-1) # (B*T,)
#
#            targets_flat = Y.view(-1) # flatten to (batch_size*block_size)
#
#            #Compare and calculate mean accuracy
#            #(1,)
#            acc = (predictions == targets_flat).float().mean()
#
#
#            losses[k] = loss.item()
#            accuracies[k] = acc.item()
#        out[split + '_loss'] = losses.mean()
#        out[split + '_acc'] = accuracies.mean()
#    model.train()
#    return out

@torch.no_grad()
def estimate_stats_target_token():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        accuracies = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split) # (batch_size, block_size)

            # MOVE TO GPU HERE (Just-in-time for inference)
            X, Y = X.to(device), Y.to(device)

            # logits, loss = model(X, Y)
            logits, loss = m(X, Y)  # (B,T,C), (1)

            # --- MODIFIED SECTION ---
            # 1. Slice logits to get only the nth token's predictions
            # logits shape: (Batch, Block_Size, Vocab) -> (Batch, Vocab)
            logits_n = logits[:, target_token_idx, :]
            
            # 2. Slice targets to get only the nth token's correct label
            # Y shape: (Batch, Block_Size) -> (Batch,)
            targets_n = Y[:, target_token_idx]

            # 3. Calculate Accuracy on just this token
            predictions = torch.argmax(logits_n, dim=-1) # (Batch,)
            acc = (predictions == targets_n).float().mean()
            # ------------------------


            losses[k] = loss.item()
            accuracies[k] = acc.item()
        out[split + '_loss'] = losses.mean()
        out[split + '_acc'] = accuracies.mean()
    model.train()
    return out

class Head(nn.Module):

    def __init__(self, head_size):
        # head_size = n_embd // n_head
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # create a non-parameter buffer(not updated) lower triangular matrix
        # refered as self.tril
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        # B=batch_size, T=length of sequence C=n_embd

        k = self.key(x)
        q = self.query(x)

        # B=batch_size, T=length of sequence C=head_size
        B,T,C = k.shape
        #compute attention scores
        wei = q @ k.transpose(-2, -1) * C**-0.5 # (B,T,C) @ (B,C,T) -> (B,T,T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B,T,T), masking upper triangular with -inf
        # for fixed batch, fixed row, softmax along the columns
        wei = F.softmax(wei, dim=-1) #(B,T,T)

        v = self.value(x)
        out = wei @ v #(B,T,T) @ (B,T,C) -> (B,T,C)
        return out
    

class HeadOrthoKQ(nn.Module):

    def __init__(self, head_size, divide_rank_by=1):
        # head_size = n_embd // n_head
        super().__init__()
        self.head_size = head_size

        #self.key = nn.Linear(n_embd, head_size, bias=False)
        #self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # x : (block_size, n_embd)
        # Q = x @ (Wq * L1).T : (block_size, head_size)
        # K = x @ (Wk * L1).T : (block_size, head_size)
        # (Wq * L1) : (head_size, n_embd)
        # (Wk * L1) : (head_size, n_embd)
        # Wq : (head_size, n_embd)
        # Wk : (head_size, n_embd)
        self.wq = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(n_embd, head_size//divide_rank_by)))
        self.L1 = nn.Parameter(torch.ones(head_size))
        self.wk = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(n_embd, head_size//divide_rank_by)))

        # create a non-parameter buffer(not updated) lower triangular matrix
        # refered as self.tril
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        # B=batch_size, T=length of sequence C=n_embd

        #k = self.key(x)
        #q = self.query(x)

        # x : (Batch, block_size, n_embd)
        # Q = x @ (Wq * L1) : (Batch, block_size, head_size//divide_rank_by)
        # K = x @ (Wk * L1) : (Batch, block_size, head_size//divide_rank_by)

        # 1. Move weights to CPU
        # 2. Perform QR decomposition on CPU
        # 3. Take the Q component ([0]) and move it back to the device (GPU)
        Wq = torch.linalg.qr(self.wq.cpu())[0].to(x.device)
        Wk = torch.linalg.qr(self.wk.cpu())[0].to(x.device)

        Q = x @ (Wq * self.L1)
        K = x @ (Wk * self.L1)



        # B=batch_size, T=length of sequence C=head_size//divide_rank_by
        B,T,C = K.shape
        #compute attention scores
        wei = Q @ K.transpose(-2, -1) * self.head_size**-0.5 # (B,T,C) @ (B,C,T) -> (B,T,T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B,T,T), masking upper triangular with -inf
        # for fixed batch, fixed row, softmax along the columns
        wei = F.softmax(wei, dim=-1) #(B,T,T)

        v = self.value(x)
        out = wei @ v #(B,T,T) @ (B,T,C) -> (B,T,C)
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        # nn.ModuleList(): Pytorch container in list format, ensure parameters correctly registered and trained by optimizer
        # Head(head_size) are instance objects of Head class
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # n_enbd == num_heads * head_size
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        # torch.cat(): concatenate all tensors resulting from h(x) (forward of Head instances)
        # concat over dim=-1 Channel dimension
        # h(x): (B,T,C=head_size)
        # torch.cat([h(x)], dim=-1) : (B,T,C1+C2+C3+C4)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out
    
class MultiHeadAttentionOrthoKQ(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        # nn.ModuleList(): Pytorch container in list format, ensure parameters correctly registered and trained by optimizer
        # Head(head_size) are instance objects of Head class
        self.heads = nn.ModuleList([HeadOrthoKQ(head_size, 2) for _ in range(num_heads)])
        # n_enbd == num_heads * head_size
        self.proj = nn.Linear(n_embd, n_embd)


    def forward(self, x):
        # torch.cat(): concatenate all tensors resulting from h(x) (forward of Head instances)
        # concat over dim=-1 Channel dimension
        # h(x): (B,T,C=head_size)
        # torch.cat([h(x)], dim=-1) : (B,T,C1+C2+C3+C4)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )
    
    def forward(self, x):
        # torch.nn.Linear always operates on the last dimension of the input tensor
        # x: (B,T,C)
        # self.net(x) apply Linear, ReLU on vectors for each word
        return self.net(x)

class FeedForwardLRA(nn.Module):
    def __init__(self, n_embd, rank):
        super().__init__()
        #self.net = nn.Sequential(
        #    nn.Linear(n_embd, 4 * n_embd),
        #    nn.ReLU(),
        #    nn.Linear(4 * n_embd, n_embd),
        #)

        # W1: (4*n_embd, n_embd)
        # W1 = (u1 * L1) @ (v1 * L1).T
        # u1: (4*n_embd, rank)
        # v1: (n_embd, rank)
        self.u1 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(4*n_embd, rank)))
        self.L1 = nn.Parameter(torch.ones(rank))
        self.v1 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(n_embd, rank)))

        self.b1 = nn.Parameter(torch.zeros(4*n_embd))

        self.gelu = nn.GELU()
        # W2: (n_embd, 4*n_embd)
        # W2 = (u2 * L2) @ (v2 * L2).T
        # u2: (n_embd, rank)
        # v2: (4*n_embd, rank)
        self.u2 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(n_embd, rank)))
        self.L2 = nn.Parameter(torch.ones(rank).float())
        self.v2 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(4*n_embd, rank)))

        self.b2 = nn.Parameter(torch.zeros(n_embd))

    
    def forward(self, x):
        # torch.nn.Linear always operates on the last dimension of the input tensor
        # x: (B,T,C)
        # self.net(x) apply Linear, ReLU on vectors for each word

        U1 = torch.linalg.qr(self.u1.cpu())[0].to(x.device)
        V1 = torch.linalg.qr(self.v1.cpu())[0].to(x.device)
        U2 = torch.linalg.qr(self.u2.cpu())[0].to(x.device)
        V2 = torch.linalg.qr(self.v2.cpu())[0].to(x.device)

        # nn.Linear(nn.ReLU(nn.Linear(x)))
        # relu(x @ W1.T + b1) @ W2.T + b2
        # W1.T = (V1 * L1) @ (U1 * L1).T
        # W2.T = (V2 * L2) @ (U2 * L2).T

        return self.gelu(x @ (V1 * self.L1) @ (U1 * self.L1).T + self.b1) @ (V2 * self.L2) @ (U2 * self.L2).T + self.b2

class FeedForwardLRALargerLatent(nn.Module):
    def __init__(self, n_embd, rank, latent_size):
        super().__init__()
        #self.net = nn.Sequential(
        #    nn.Linear(n_embd, 4 * n_embd),
        #    nn.ReLU(),
        #    nn.Linear(4 * n_embd, n_embd),
        #)

        # W1: (4*n_embd, n_embd)
        # W1 = (u1 * L1) @ (v1 * L1).T
        # u1: (4*n_embd, rank)
        # v1: (n_embd, rank)
        self.u1 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(latent_size, rank)))
        self.L1 = nn.Parameter(torch.ones(rank))
        self.v1 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(n_embd, rank)))

        self.b1 = nn.Parameter(torch.zeros(latent_size))

        self.gelu = nn.GELU()
        # W2: (n_embd, 4*n_embd)
        # W2 = (u2 * L2) @ (v2 * L2).T
        # u2: (n_embd, rank)
        # v2: (4*n_embd, rank)
        self.u2 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(n_embd, rank)))
        self.L2 = nn.Parameter(torch.ones(rank).float())
        self.v2 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(latent_size, rank)))

        self.b2 = nn.Parameter(torch.zeros(n_embd))

    
    def forward(self, x):
        # torch.nn.Linear always operates on the last dimension of the input tensor
        # x: (B,T,C)
        # self.net(x) apply Linear, ReLU on vectors for each word

        U1 = torch.linalg.qr(self.u1.cpu())[0].to(x.device)
        V1 = torch.linalg.qr(self.v1.cpu())[0].to(x.device)
        U2 = torch.linalg.qr(self.u2.cpu())[0].to(x.device)
        V2 = torch.linalg.qr(self.v2.cpu())[0].to(x.device)

        # nn.Linear(nn.ReLU(nn.Linear(x)))
        # relu(x @ W1.T + b1) @ W2.T + b2
        # W1.T = (V1 * L1) @ (U1 * L1).T
        # W2.T = (V2 * L2) @ (U2 * L2).T

        return self.gelu(x @ (V1 * self.L1) @ (U1 * self.L1).T + self.b1) @ (V2 * self.L2) @ (U2 * self.L2).T + self.b2

class FeedForwardFWLRA(nn.Module):
    def __init__(self, n_embd, rank):
        super().__init__()
        #self.net = nn.Sequential(
        #    nn.Linear(n_embd, 4 * n_embd),
        #    nn.ReLU(),
        #    nn.Linear(4 * n_embd, n_embd),
        #)

        # W1: (4*n_embd, n_embd)
        # W1 = (u1 * L1) @ (v1 * L1).T
        # u1: (4*n_embd, rank)
        # v1: (n_embd, rank)
        self.u1 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(4*n_embd, rank)))
        self.L1 = nn.Parameter(torch.ones(rank))
        self.v1 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(n_embd, rank)))

        # Inverse Fisher Information Diagonal Matrix
        # W1' = I1 W1
        #self.I1 = nn.Parameter(torch.ones(4*n_embd).float().view((4*n_embd, 1)))
        self.I1T = nn.Parameter(torch.ones(4*n_embd).float())

        self.b1 = nn.Parameter(torch.zeros(4*n_embd))

        self.gelu = nn.GELU()
        # W2: (n_embd, 4*n_embd)
        # W2 = (u2 * L2) @ (v2 * L2).T
        # u2: (n_embd, rank)
        # v2: (4*n_embd, rank)
        self.u2 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(n_embd, rank)))
        self.L2 = nn.Parameter(torch.ones(rank).float())
        self.v2 = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(4*n_embd, rank)))

        # Inverse Fisher Information Diagonal Matrix
        # W2' = I2 W2
        #self.I2 = nn.Parameter(torch.ones(n_embd).float().view((n_embd, 1)))
        self.I2T = nn.Parameter(torch.ones(n_embd).float())

        self.b2 = nn.Parameter(torch.zeros(n_embd))

    
    def forward(self, x):
        # torch.nn.Linear always operates on the last dimension of the input tensor
        # x: (B,T,C)
        # self.net(x) apply Linear, ReLU on vectors for each word

        # Offload QR to CPU, then return to GPU
        # We index [0] to get the Q matrix and discard R
        U1 = torch.linalg.qr(self.u1.cpu())[0].to(x.device)
        V1 = torch.linalg.qr(self.v1.cpu())[0].to(x.device)
        U2 = torch.linalg.qr(self.u2.cpu())[0].to(x.device)
        V2 = torch.linalg.qr(self.v2.cpu())[0].to(x.device)

        # nn.Linear(nn.ReLU(nn.Linear(x)))
        # relu(x @ W1.T + b1) @ W2.T + b2
        # W1.T = (V1 * L1) @ (U1 * L1).T
        # W2.T = (V2 * L2) @ (U2 * L2).T

        return self.gelu((x @ (V1 * self.L1) @ (U1 * self.L1).T * self.I1T) + self.b1) @ (V2 * self.L2) @ (U2 * self.L2).T * self.I2T + self.b2


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(num_heads=n_head, head_size=head_size)
        self.ffwd = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class BlockLRA(nn.Module):
    def __init__(self, n_embd, n_head, rank):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(num_heads=n_head, head_size=head_size)
        #self.sa = MultiHeadAttentionOrthoKQ(num_heads=n_head, head_size=head_size)
        #self.ffwd = FeedForward(n_embd)
        #self.ffwd = FeedForwardLRA(n_embd=n_embd, rank=rank)
        #self.ffwd = FeedForwardFWLRA(n_embd=n_embd, rank=rank)
        self.ffwd = FeedForwardLRALargerLatent(n_embd=n_embd, rank=rank, latent_size=890)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class AbsolutePositionalEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        pe = torch.zeros((num_embeddings, embedding_dim))

        # (num_embeddings, 1)
        pos = torch.arange(0, num_embeddings, dtype=torch.float).unsqueeze(1)
        # 1/(1000^(k/d_model)) = 1000^(-k/d_model)
        # = e^(-k/d_model * ln(1000))
        col = torch.exp(torch.arange(start=0, end=embedding_dim, step=2, dtype=torch.float) * (-math.log(10000.0) / embedding_dim))

        pe[:, 0::2] = torch.sin(pos * col)
        pe[:, 1::2] = torch.cos(pos * col)

        # create a buffer that is not updated by gradient
        self.register_buffer('pe', pe)

    def forward(self, position_vec):
        # position_vec.size: (T)
        T = position_vec.shape[0]
        #print(T)
        #print(f'self.pe[:T, :] =\n {self.pe[:T, :]}')
        return self.pe[:T, :]
        


class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # chars are embedded as vec of dim n_embd
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd, device=device)
        # each chars in a sequence get a positional embedding
        # self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # use Absolute Positional Embedding instead
        self.ape = AbsolutePositionalEmbedding(block_size, n_embd)
        '''
        # self attention head
        self.sa_heads = MultiHeadAttention(num_heads=4, head_size=n_embd//4)
        
        # always operates on the last dimension of the input tensor
        self.ffwd = FeedForward(n_embd) # (B,T,C)->(B,T,C)
        '''
        self.blocks = nn.Sequential(
            #Block(n_embd=n_embd, n_head=num_attention_heads[0]),
            #Block(n_embd=n_embd, n_head=num_attention_heads[1]),
            BlockLRA(n_embd=n_embd, n_head=num_attention_heads[0], rank=n_embd//2),
            BlockLRA(n_embd=n_embd, n_head=num_attention_heads[1], rank=n_embd//2),

            nn.LayerNorm(n_embd),   # layer norm at the end of transformer
        ) # 1.9968, val loss 2.0880



        # go from token embeddings to logits: n_embd -> vocab_size
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are size (B, T), type integers
        B, T = idx.shape

        # token embeddings for each char
        tok_emb = self.token_embedding_table(idx) # (B, T, C=n_embd)
                        # B x T array of float vectors of length C
        
        # each chars have position [0,1,2,...,T-1] \eeq torch.arange(T)
        # positional embedding for each position is self.positional_embedding_table([0,1,2,...,T-1])
        # pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T) -> (T,C=n_embd)
        # # use Absolute Positional Embedding instead
        pos_emb = self.ape(torch.arange(T, device=device))
        x = tok_emb + pos_emb # (B,T,C) + (T,C) -> (B,T,C) broadcasting
        '''
        x = self.sa_heads(x) # apply embedded chars to self attention, (B,T,C)
        
        x = self.ffwd(x) # (B,T,C), linear, relu on Channel vectors
        '''
        x = self.blocks(x) # (B,T,C)

        logits = self.lm_head(x) #(B,T,vocab_size)

        if targets == None:
            loss = None
        else:
            #B, T, C = logits.shape
            #logits = logits.view(B*T, C)
            #targets = targets.view(B*T) # equivalent to targets.view(-1)
            #loss = F.cross_entropy(logits, targets)

            # --- MODIFIED SECTION ---
            # Instead of flattening B*T, we slice the specific index n
            
            # logits: (B, T, Vocab) -> (B, Vocab)
            logits_at_n = logits[:, target_token_idx, :]
            
            # targets: (B, T) -> (B)
            targets_at_n = targets[:, target_token_idx]
            
            loss = F.cross_entropy(logits_at_n, targets_at_n)
            # ------------------------

        return logits, loss # (B,T,C), (1)
    
    def generate(self, idx, max_new_tokens):
        # idx is (B,T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            # This means that
            # the model looks only the last block_size many words
            # which is the context window of the model.
            idx_cond = idx[:, -block_size:]

            logits, loss = self(idx_cond) # calling forward(idx, targets=None)

            logits = logits[:, -1, :] # (B,1,C)->(B,C), contain only last character's vector embedding

            probs = F.softmax(logits, dim=-1) # (B, C), softmax along the C dimension

            #idx_next = torch.multinomial(probs, num_samples=1) # (B,1)
            idx_next = torch.argmax(probs, dim=-1).unsqueeze(-1)

            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx


model = BigramLanguageModel()

m = model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0, betas=(0.9, 0.98))

lr_lambda = lambda step: min(1.0, (step + 1) / warmup_updates)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lr_lambda=lr_lambda
)


#idx = torch.zeros((1,1), dtype=torch.long, device=device)
#print(decode(m.generate(idx=idx, max_new_tokens=1)[0].tolist()))
context = torch.tensor([[1,98,1,97],[1,98,2,97],[2,98,1,97],[2,98,2,97],[1,98,3,97],[3,98,1,97],[2,98,3,97],[3,98,3,97]], dtype=torch.long, device=device)
print(m.generate(idx=context, max_new_tokens=1).tolist())


params = ''
for (i, num_heads) in enumerate(num_attention_heads):
    params += f'\nblock{i} {num_heads} heads'
params +=f'''
batch_size {batch_size}
block_size {block_size}
max_iters {max_iters}
eval_interval {eval_interval}
learning_rate {learning_rate}
device {device}
eval_iters {eval_iters}
n_embd {n_embd}'''
print(params)

#-checkpoint loading logic--------------------
start_iter = 0
if os.path.exists(SAVE_PATH):
    print(f"Found checkpoint at {SAVE_PATH}. Loading...")
    checkpoint = torch.load(SAVE_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_iter = checkpoint['iter_num'] + 1 # Resume from the next iteration
    print(f"Resuming training from iteration {start_iter}")
else:
    print("No checkpoint found. Starting training from scratch.")
    # If starting from scratch, create/overwrite the log file with headers
    with open(LOG_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['iter', 'train_loss', 'train_acc', 'val_loss', 'val_acc'])
#---------------------------------------------


time_before_train = datetime.datetime.now()

for iter in range(start_iter, max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        #losses = estimate_loss()
        #print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        #stats = estimate_stats()
        stats = estimate_stats_target_token()
        print(f"step {iter}",
              f"train loss {stats['train_loss']:.4f} (acc {stats['train_acc']:.2%}) ",
              f"val loss {stats['val_loss']:.4f} (acc {stats['val_acc']:.2%})"
              )
        #Append stats to CSV file
        with open(LOG_PATH, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([iter, stats['train_loss'], stats['train_acc'], stats['val_loss'], stats['val_acc']])

    if iter % 2000 == 0:
        #torch.save(model.state_dict(), SAVE_PATH)
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'iter_num': iter
        }
        torch.save(checkpoint, SAVE_PATH)

    # sample a batch of trainig data
    xb, yb = get_batch('train')

    # MOVE TO GPU HERE (Just-in-time for forward pass)
    xb, yb = xb.to(device), yb.to(device)

    # evaluate the loss
    logits, loss = m(xb, yb) # calling forward()
    optimizer.zero_grad(set_to_none=True) # zero out gradients from previous step
    loss.backward()
    optimizer.step()
    scheduler.step()

#torch.save(model.state_dict(), SAVE_PATH)
checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'iter_num': max_iters - 1
}
torch.save(checkpoint, SAVE_PATH)

# Log final stats
with open(LOG_PATH, 'a', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([max_iters, stats['train_loss'], stats['train_acc'], stats['val_loss'], stats['val_acc']])

#stats = estimate_stats()
stats = estimate_stats_target_token()
print(f"step {max_iters} ",
      f"train loss {stats['train_loss']:.4f} (acc {stats['train_acc']:.2%}) ",
      f"val loss {stats['val_loss']:.4f} (acc {stats['val_acc']:.2%})")

time_after_train = datetime.datetime.now()
print(f'training time = {time_after_train - time_before_train}')

# context = [[0]] is the first word for the language model to start
#                 generating its sentence with.
#                 0 in the vocabulary represents \n(newline).
#context = torch.zeros((1,1), dtype=torch.long, device=device)
context = torch.tensor([[1,98,1,97],[1,98,2,97],[2,98,1,97],[2,98,2,97],[1,98,3,97],[3,98,1,97],[2,98,3,97],[3,98,3,97]], dtype=torch.long, device=device)
# This essentially runs m.generate([[0]]).
# This means that a \n is given to the model
# for the model to generate the next token.
# The model will be generating 500 tokens.
# The model's context window is block_size tokens, but it will 
# continue to generate max_new_tokens many tokens.
#print(decode(m.generate(idx=context, max_new_tokens=1)[0].tolist()))
print(m.generate(idx=context, max_new_tokens=1).tolist())