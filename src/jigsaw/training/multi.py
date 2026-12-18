import os, time, resource, numpy as np
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(57211)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
rng = np.random.default_rng(57211)
fold = np.load('fold.npy')
ix = np.flatnonzero(fold == 0)
val = np.flatnonzero(fold != 0)
labels = np.load('targets.npy', mmap_mode='r')
words = np.memmap('idx.bin', dtype='int32', mode='r', shape=(len(fold), 128))
lengths = np.fromfile('len.bin', dtype='int32')

def reprs():

    def read(n):
        return torch.load(n, map_location='cpu', weights_only=True)
    cnn = read('../../r2/jigsaw/net2.pt')
    dan = read('../../r2/jigsaw/dan1.pt')
    lst = read('lstm4.pt')
    lst2 = read('../../r3/jigsaw/lstm2.pt')
    dan3 = read('../../r2/jigsaw/dan3.pt')
    q = cnn['frozen.weight']
    learn = cnn['learn.weight']
    n = len(q)

    def z(x):
        x = (x - x[2:5000].mean(0)) / (x[2:5000].std(0) + 0.008)
        return x.clamp(-8.0, 8.0)
    proj = F.silu(F.linear(torch.cat([q, 3.0 * torch.cat([learn, learn[1:2].expand(n - len(learn), -1)])], 1), cnn['proj.weight'], cnn['proj.bias']))
    emb = dan['vocab.weight'][:n]
    ec = (emb - emb[2:6000].mean(0)) / (emb[2:6000].std(0) + 0.01)
    ec[0] = 0
    x = torch.cat([torch.from_numpy(np.load('emb300.npy')) * 0.72, ec.clamp(-7, 7) * 2.3], 1)
    recur = F.silu(F.linear(x, lst['dim.weight']))
    features = torch.cat([z(recur), z(proj), z(dan3['vocab.weight'][:n]), z(emb), z(F.silu(F.linear(x, lst2['dim.weight']))[:, :24])], 1)
    features[0, :] = 0
    return features.contiguous()

class Multi(nn.Module):

    def __init__(self):
        super().__init__()
        source = reprs()
        self.lookup = nn.Embedding.from_pretrained(source, padding_idx=0)
        self.compress = nn.Linear(source.shape[1], 32)
        self.seq = nn.LSTM(32, 24, bidirectional=True)
        self.local = nn.Linear(48, 25)
        self.head = nn.Sequential(nn.BatchNorm1d(32 + 2 * 48 + 25), nn.Dropout(0.21), nn.Linear(32 + 2 * 48 + 25, 80), nn.SiLU(), nn.BatchNorm1d(80), nn.Dropout(0.18), nn.Linear(80, 18))

    def forward(self, tokens):
        mask = tokens.ne(0).unsqueeze(2)
        x = F.silu(self.compress(self.lookup(tokens))) * mask
        h = self.seq(x)[0]
        u = h * mask
        q = self.local(h)
        att = F.softmax(q[:, :, :1].masked_fill(~mask, -10000.0), dim=0)
        ll = mask.sum(0)
        return self.head(torch.cat([x.max(0).values, u.max(0).values, u.sum(0) / ll, (att * q[:, :, 1:]).sum(0), ll.float().log()], 1))

def plan(ids, train):
    h = lengths[ids]
    out = []
    bins = [0, 8, 16, 24, 32, 42, 54, 68, 82, 96, 110, 128]
    for a, b in zip(bins, bins[1:]):
        j = ids[(h > a) & (h <= b)]
        if train:
            rng.shuffle(j)
        count = (len(j) + 511) // 512
        out.extend(np.array_split(j, count))
    if train:
        rng.shuffle(out)
    return out

def feat(j):
    return torch.from_numpy(words[j, :lengths[j].max()].T.copy())

def show(*args):
    print(*args, round(time.time() - tic, 2), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1), flush=True)
tic = time.time()
net = Multi()
opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.001)
yy = labels[ix, 0]
sub = (labels[ix, 7:] >= 0.5).any(1)
hard = yy >= 0.5
keep = np.where(sub, 1.0, np.where(hard, 1.0, np.where(yy >= 0.2, 0.34, 0.078)))
inv = np.ones(len(fold), 'float32')
inv[ix] = ((1.0 + 1.8 * sub + 0.3 * hard) * 0.32 / keep).astype('float32')
show('start')
for e, lr in enumerate([0.0035, 0.0022, 0.0014, 0.0008], 1):
    train = ix[rng.random(len(ix)) < keep]
    groups = plan(train, True)
    net.train()
    tot = 0
    show(e, len(train), len(groups))
    for j, ids in enumerate(groups):
        opt.param_groups[0]['lr'] = lr * (1.0 - 0.3 * j / len(groups))
        opt.zero_grad(set_to_none=True)
        p = net(feat(ids))
        d = torch.from_numpy(labels[ids])
        yt = d[:, 0]
        z = (yt >= 0.5).float()
        sg = (d[:, 7:] >= 0.5).float()
        s = sg.max(1).values
        target = torch.cat([(0.92 * z + 0.08 * yt)[:, None], d[:, :7], s[:, None], sg], axis=1)
        bce = F.binary_cross_entropy_with_logits(p, target, reduction='none')
        wt = torch.from_numpy(inv[ids])
        pair = p[z > 0, 0, None] - p[z == 0, 0][None, :]
        importance = 0.65 + s[z == 0][None, :] + s[z > 0, None] * 0.95
        if pair.numel():
            ploss = (F.softplus(-pair) * importance).mean()
        else:
            ploss = 0.0
        loss = (wt * (bce[:, 0] + 0.6 * bce[:, 1] + 1.4 * bce[:, 2:8].mean(1))).mean() + 0.3 * bce[:, 8].mean() + 1.7 * bce[:, 9:].mean() + 0.47 * ploss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        tot += loss.item()
        if j in [1, 15, 40] or j % 150 == 149:
            show(e, j, tot / (j + 1))
        if Path('early').exists() and j >= 75:
            break
    net.eval()
    with torch.no_grad():
        preds = np.empty((len(fold), 18), np.float32)
        for k, ii in enumerate(plan(val, False)):
            preds[ii] = net(feat(ii)).numpy()
            if k == 99:
                show('inference', e, k)
        a = preds[val]
        assert np.isfinite(a).all()
        torch.save({k: v for k, v in net.state_dict().items() if k != 'lookup.weight'}, f'multi{e}.pt')
        np.save('m_tmp.npy', a)
        os.replace('m_tmp.npy', f'multi{e}.npy')
    del preds
    show('complete', e)
    if Path('stop').exists() or Path('early').exists():
        break
