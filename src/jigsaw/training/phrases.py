"""Unigram, bigram and skip-gram rank estimator with lexical identity augmentation."""
from pathlib import Path
import torch, time, resource, numpy as np, os
from torch import nn
import torch.nn.functional as F
import ast
clock = time.time()

def report(*a):
    print(*a, round(time.time() - clock, 2), int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(5816)
rng = np.random.default_rng(5816)
f = np.load('fold.npy')
fit = np.flatnonzero(f == 0)
evals = np.flatnonzero(f > 0)
length = np.fromfile('len.bin', dtype='int32')
idx = np.empty(int(length.sum()), 'uint16')
offset = length.cumsum() - length
with open('idx.bin', 'rb') as fi:
    p = 0
    for off in range(0, len(f), 4096):
        v = np.fromfile(fi, dtype='int32', count=128 * 4096).reshape(-1, 128)
        v[v >= 65535] = 1
        u = v[v > 0]
        idx[p:p + len(u)] = u
        p += len(u)
    assert p == len(idx)
idx = np.r_[idx, np.zeros(128, dtype='uint16')]
t = np.load('targets.npy', mmap_mode='r')
lex = ast.literal_eval(Path('../../r3/jigsaw/language.py').read_text().split('lexicons=', 1)[1].split('# Encoding', 1)[0])
vocab = {s.rstrip(b'\n').decode('utf8'): j + 2 for j, s in enumerate(open('vocab.txt', 'rb'))}
neutral = np.arange(65536, dtype='i')
for l in lex[:9]:
    for w in l.split():
        if vocab.get(w, 10 ** 7) < 65535:
            neutral[vocab[w]] = 65535
neutral = torch.from_numpy(neutral)

def retrieve(ib):
    v = length[ib]
    a = np.arange(v.max(), dtype=np.int32)
    z = idx[offset[ib, None] + a[None, :]].astype('i')
    z[a[None, :] >= v[:, None]] = 0
    return torch.from_numpy(z)

class Network(nn.Module):

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(65536, 32, sparse=True, padding_idx=0)
        self.pairs = nn.Embedding(393217, 12, sparse=True, padding_idx=0)
        self.skip = nn.Embedding(131073, 8, sparse=True, padding_idx=0)
        for m in (self.tokens, self.pairs, self.skip):
            nn.init.normal_(m.weight, 0, 0.012)
            m.weight.data[0].zero_()
        self.head = nn.Sequential(nn.BatchNorm1d(105), nn.Dropout(0.16), nn.Linear(105, 80), nn.SiLU(), nn.Dropout(0.2), nn.Linear(80, 11))

    def forward(self, x):
        prior = F.pad(x[:, :-1], (1, 0))
        N = x.ne(0).sum(1, keepdim=True).float()
        ids = x * 159173 + prior * 699739
        ids = (ids ^ ids >> 14) * 151777
        q = F.pad(x[:, :-2], (2, 0))[:, :x.size(1)]
        k = neutral[x.long()]
        old = neutral[q.long()]
        skip = k * 739019 + old * 675037
        skip = (skip ^ skip >> 16) * 753977
        den = N.sqrt()

        def agg(w):
            return [w.sum(1) / den, w.max(1).values]
        a = agg(self.tokens(x))
        b = agg(self.pairs((ids.remainder(393216) + 1).masked_fill(x == 0, 0)))
        s = agg(self.skip(((skip & 131071) + 1).masked_fill(x == 0, 0)))
        return self.head(torch.cat(a + b + s + [N.log()], 1))

def batches(ii, sh):
    ll = length[ii]
    out = []
    for a, b in zip([0, 10, 19, 31, 48, 72, 98], [10, 19, 31, 48, 72, 98, 128]):
        z = ii[(ll > a) & (ll <= b)]
        if sh:
            rng.shuffle(z)
        out.extend(np.array_split(z, (len(z) + 767) // 768))
    if sh:
        rng.shuffle(out)
    return out
net = Network()
opt = torch.optim.AdamW(net.head.parameters(), lr=0.006)
sparse = torch.optim.Adagrad([net.pairs.weight, net.tokens.weight, net.skip.weight], lr=0.049)
positive = t[fit, 0] >= 0.5
sub = (t[fit, 7:] >= 0.5).any(1)
soft = t[fit, 0] > 0.12
keep = np.where(positive | sub, 1.0, np.where(soft, 0.8, 0.36))
wt = np.ones(len(f), dtype=np.float32)
wt[fit] = 0.5 * (1 + 1.75 * sub + 0.48 * positive) / keep
report('start')
for epoch, lr in enumerate([0.006], 1):
    net.train()
    batches_tr = batches(fit[rng.random(len(fit)) < keep], True)
    total = 0.0
    report('training', epoch, len(batches_tr))
    for j, ib in enumerate(batches_tr):
        opt.param_groups[0]['lr'] = lr * (1 - 0.25 * j / len(batches_tr))
        sparse.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        y = torch.from_numpy(t[ib])
        z = y[:, 0]
        h = (z >= 0.5).float() * 0.94 + 0.06 * z
        g = (y[:, 7:] >= 0.5).any(1).float()
        labels = torch.column_stack([h, y[:, :7], (z > 0.0001).float(), (z > 0.25).float(), g])
        p = net(retrieve(ib))
        b = F.binary_cross_entropy_with_logits(p, labels, reduction='none')
        loss = (torch.from_numpy(wt[ib]) * (b[:, 0] + 0.71 * b[:, 1] + 1.55 * b[:, 2:8].mean(1))).mean() + 0.73 * b[:, 8:10].mean() + 0.25 * b[:, 10].mean()
        loss.backward()
        opt.step()
        sparse.step()
        total += loss.item()
        if j in (2, 40) or j % 250 == 249:
            report(epoch, j, total / (j + 1))
        if Path('earlyphrases').exists() and j >= 150:
            break
    net.eval()
    out = np.empty((len(f), 11), 'float32')
    with torch.no_grad():
        for ib in batches(evals, False):
            out[ib] = net(retrieve(ib)).numpy()
    v = out[evals]
    assert np.isfinite(v).all()
    np.save('ph_tmp.npy', v)
    os.replace('ph_tmp.npy', f'ph{epoch}.npy')
    torch.save(net.state_dict(), f'ph{epoch}.pt')
    report('complete', epoch)
    del out
    if Path('stopphrases').exists() or Path('earlyphrases').exists():
        break
