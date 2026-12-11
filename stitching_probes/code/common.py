import math, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.environ.get("STITCH_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # data/input.txt (Tiny Shakespeare), runs/ and out/ live here
text = open(f"{ROOT}/data/input.txt").read()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n_split = int(0.9 * len(data)); train_data, val_data = data[:n_split], data[n_split:]
V = len(chars)
CTX, D, N_LAYER, N_HEAD = 64, 128, 4, 4
BATCH, STEPS, WARMUP = 32, 3000, 100
LAYERS = ["emb"] + [f"block{i+1}" for i in range(N_LAYER)]   # stitch/probe points (residual stream)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        self.register_buffer("mask", torch.tril(torch.ones(CTX, CTX)).bool())
    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, N_HEAD, D // N_HEAD).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(D // N_HEAD)
        att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, D), nn.Parameter(0.02 * torch.randn(1, CTX, D))
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.ln_f, self.head = nn.LayerNorm(D), nn.Linear(D, V, bias=False)
    def bottom(self, idx, k):            # residual stream after layer k (0 = embedding)
        x = self.tok(idx) + self.pos[:, : idx.shape[1]]
        for b in self.blocks[:k]: x = b(x)
        return x
    def top(self, x, k):
        for b in self.blocks[k:]: x = b(x)
        return self.head(self.ln_f(x))
    def forward(self, idx): return self.top(self.bottom(idx, 0), 0)
    def reps(self, idx):
        x = self.tok(idx) + self.pos[:, : idx.shape[1]]; out = [x]
        for b in self.blocks: x = b(x); out.append(x)
        return out

class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99)):
        super().__init__(params, dict(lr=lr, betas=betas))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None: continue
                m = self.state[p].setdefault("m", torch.zeros_like(p))
                p.add_(torch.sign(b1 * m + (1 - b1) * p.grad), alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)

LRS = {"sgd": 1.0, "adamw": 3e-3, "lion": 1e-3}
def make_opt(name, params, lr=None):
    lr = lr or LRS[name]
    if name == "sgd":   return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "adamw": return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    return Lion(params, lr=lr)

def lr_at(step, peak, steps=STEPS):
    if step < WARMUP: return peak * (step + 1) / WARMUP
    t = (step - WARMUP) / (steps - WARMUP)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

def get_batch(seed, step, split="train", batch=BATCH):
    src = train_data if split == "train" else val_data
    g = torch.Generator().manual_seed(1_000_003 * (seed + 1) + step)
    ix = torch.randint(len(src) - CTX - 1, (batch,), generator=g)
    return torch.stack([src[i:i + CTX] for i in ix]), torch.stack([src[i + 1:i + CTX + 1] for i in ix])

# fixed held-out eval set (first half of val) and probe set (second half of val): disjoint
def fixed_set(lo, hi, n, seed):
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(lo, hi - CTX - 1, (n,), generator=g)
    return torch.stack([val_data[i:i + CTX] for i in ix]), torch.stack([val_data[i + 1:i + CTX + 1] for i in ix])
H = len(val_data) // 2
EX, EY = fixed_set(0, H, 128, 1)          # 128 x 64 = 8192 positions for loss
PX, PY = fixed_set(H, len(val_data), 128, 2)  # probe / GULP set

@torch.no_grad()
def eval_loss(model, X=None, Y=None):
    X = EX if X is None else X; Y = EY if Y is None else Y
    return F.cross_entropy(model(X).reshape(-1, V), Y.reshape(-1)).item()
