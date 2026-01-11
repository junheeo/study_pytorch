import torch
import torch.nn as nn
from torch.nn import functional as F
import math

import datetime

# path to where model's weights are stored
SAVE_PATH = "nanogpt_ape_copy256_16_lra_weights.pth"

# hyperparameters
batch_size = 32 # how many independent sequences will we process in parallel
block_size = 16 # what is the maximum context length for predictions
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
device = 'cpu'
#device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
eval_iters = 200
n_embd = 256 # size of vector chars are embedded as
num_attention_heads=[8,8] # num of attention heads for each block
# --------------------------

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

# encode entire dataset and store into torch.Tensor
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# dataloader that gets batch of inputs and targets
def get_batch(split):
    data = train_data if split=='train' else val_data
    ix = torch.randint(low=0, high=len(data)-block_size, size=(batch_size,))
    x = torch.stack([ data[i: i+block_size] for i in ix ])
    y = torch.stack([ data[i+1: i+block_size+1] for i in ix ])

    # # FIX: Move the batches to the correct device (MPS/CUDA)
    #x, y = x.to(device), y.to(device)
    
    return x, y

#       v--
# 0 1 2 3 4
# 5-2=3

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)

            # MOVE TO GPU HERE (Just-in-time for inference)
            X, Y = X.to(device), Y.to(device)

            # logits, loss = model(X, Y)
            logits, loss = m(X, Y)

            losses[k] = loss.item()
        out[split] = losses.mean()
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

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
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

        self.relu = nn.ReLU()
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

        U1, _ = torch.linalg.qr(self.u1)
        V1, _ = torch.linalg.qr(self.v1)
        U2, _ = torch.linalg.qr(self.u2)
        V2, _ = torch.linalg.qr(self.v2)

        # nn.Linear(nn.ReLU(nn.Linear(x)))
        # relu(x @ W1.T + b1) @ W2.T + b2
        # W1.T = (V1 * L1) @ (U1 * L1).T
        # W2.T = (V2 * L2) @ (U2 * L2).T

        return self.relu(x @ (V1 * self.L1) @ (U1 * self.L1).T + self.b1) @ (V2 * self.L2) @ (U2 * self.L2).T + self.b2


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
        #self.ffwd = FeedForward(n_embd)
        self.ffwd = FeedForwardLRA(n_embd=n_embd, rank=rank)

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
        col = torch.exp(torch.arange(start=0, end=embedding_dim, step=2, dtype=torch.float) * math.log(1000.0) / embedding_dim)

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
            BlockLRA(n_embd=n_embd, n_head=num_attention_heads[0], rank=n_embd//4),
            BlockLRA(n_embd=n_embd, n_head=num_attention_heads[1], rank=n_embd//4),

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
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T) # equivalent to targets.view(-1)
            loss = F.cross_entropy(logits, targets)

        return logits, loss
    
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

            idx_next = torch.multinomial(probs, num_samples=1) # (B,1)

            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx


model = BigramLanguageModel()

m = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)




idx = torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(m.generate(idx=idx, max_new_tokens=100)[0].tolist()))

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

time_before_train = datetime.datetime.now()

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    if iter % 2000 == 0:
        torch.save(model.state_dict(), SAVE_PATH)

    # sample a batch of trainig data
    xb, yb = get_batch('train')

    # MOVE TO GPU HERE (Just-in-time for forward pass)
    xb, yb = xb.to(device), yb.to(device)

    # evaluate the loss
    logits, loss = m(xb, yb) # calling forward()
    optimizer.zero_grad(set_to_none=True) # zero out gradients from previous step
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), SAVE_PATH)

losses = estimate_loss()
print(f"step {max_iters}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

time_after_train = datetime.datetime.now()
print(f'training time = {time_after_train - time_before_train}')

# context = [[0]] is the first word for the language model to start
#                 generating its sentence with.
#                 0 in the vocabulary represents \n(newline).
context = torch.zeros((1,1), dtype=torch.long, device=device)
# This essentially runs m.generate([[0]]).
# This means that a \n is given to the model
# for the model to generate the next token.
# The model will be generating 500 tokens.
# The model's context window is block_size tokens, but it will 
# continue to generate max_new_tokens many tokens.
print(decode(m.generate(idx=context, max_new_tokens=500)[0].tolist()))