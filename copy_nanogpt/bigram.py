with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print('length of text in characters is ',len(text))
#print('first 1000 characters:\n',text[:1000])

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(''.join(chars))
print(vocab_size)

# map characters to integers
# stoi: dict with key char value int
stoi = {ch: i for i, ch in enumerate(chars)} # chars is sorted
# itos: dict with key char value int
itos = {i: ch for i, ch in enumerate(chars)} # chars is sorted
# encode: sentence -> list of int
encode = lambda s: [stoi[c] for c in s]
# decode: list of int -> sentence
decode = lambda l: "".join([itos[i] for i in l])
print('encode(\'hii there\') = ', encode('hii there'))
print(decode(encode('hii there')))

# encode entire dataset and store into torch.Tensor
import torch
data = torch.tensor(encode(text), dtype=torch.long)
print(data.shape, data.type)
#print(data[:1000])

# split data into training and validation data
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# chunck size of characters model is trained at a time
block_size = 8
print('we will be training ',train_data[:block_size+1])

'''
x = train_data[:block_size]
y = train_data[1:block_size+1]
for t in range(block_size):
    context = x[:t+1]
    target = y[t]
    print(f'when input context is {context} the target: {target}')
'''

torch. manual_seed(1337)
batch_size = 4
block_size = 8
def get_batch(split):
    data = train_data if split=='train' else val_data
    ix = torch.randint(low=0, high=len(data)-block_size, size=(batch_size,))
    x = torch.stack([ data[i: i+block_size] for i in ix ])
    y = torch.stack([ data[i+1: i+block_size+1] for i in ix ])
    return x, y

xb, yb = get_batch('train')
print('inputs: ')
print(xb.shape)
print(xb)
print('targets: ')
print(yb.shape)
print(yb)

print('---')

for b in range(batch_size):
    for t in range(block_size):
        context = xb[b, :t+1]
        target = yb[b,t]
        print(f'when input is {context} the target {target}')


import torch
import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1337)

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are size (B, T), type integers

        logits = self.token_embedding_table(idx) # (B, T, C)
                        # B x T array of float vectors of length C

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
            logits, loss = self(idx) # calling forward(idx, targets=None)

            print('shape of logits: ',logits.shape)
            logits = logits[:, -1, :] # (B,1,C)->(B,C), contain only last character's vector embedding
            print('shape of logits: ',logits.shape)

            probs = F.softmax(logits, dim=-1) # (B, C), softmax along the C dimension

            idx_next = torch.multinomial(probs, num_samples=1) # (B,1)

            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx


m = BigramLanguageModel(vocab_size)
logits, loss = m(xb, yb) # calling the forward() method
print(logits.shape)
print(loss)

idx = torch.zeros((1,1), dtype=torch.long)
print(decode(m.generate(idx=idx, max_new_tokens=100)[0].tolist()))

optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

batch_size = 32
for steps in range(20000):

    # sample a batch of trainig data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = m(xb, yb) # calling forward()
    optimizer.zero_grad(set_to_none=True) # zero out gradients from previous step
    loss.backward()
    optimizer.step()

print(loss.item())

print(decode(m.generate(idx=idx, max_new_tokens=500)[0].tolist()))
