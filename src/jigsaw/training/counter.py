"""Estimate contextual shifts by repeating inference with textual interventions."""
import gc, os, time, resource
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(57213)
tic = time.time()

def info(*a):
    print(*a, round(time.time() - tic, 1), int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)

def projections():
    v = np.load('emb300.npy', mmap_mode='r')
    d = torch.load('../../r2/jigsaw/dan1.pt', map_location='cpu', weights_only=True)['vocab.weight'][:len(v)]
    s = (d - d[2:6000].mean(0)) / (d[2:6000].std(0) + 0.01)
    s[0] = 0
    w = state['dim.weight']
    out = []
    for l in range(0, len(v), 2048):
        x = torch.from_numpy(v[l:l + 2048].copy())
        a = torch.cat([x * 0.72, s[l:l + 2048].clamp(-7, 7) * 2.3], 1)
        out.append(F.silu(F.linear(a, w)))
    return nn.Embedding.from_pretrained(torch.cat(out, 0), padding_idx=0)

class Net(nn.Module):

    def __init__(self):
        super().__init__()
        self.emb = projections()
        self.recur = nn.LSTM(32, 20, bidirectional=True)
        self.pred = nn.Sequential(nn.BatchNorm1d(112), nn.Dropout(0.25), nn.Linear(112, 64), nn.SiLU(), nn.BatchNorm1d(64), nn.Dropout(0.23), nn.Linear(64, 8))
        self.load_state_dict({k: v for k, v in state.items() if not k.startswith('dim.')}, strict=False)

    def forward(self, ids):
        m = ids.ne(0).unsqueeze(2)
        x = self.emb(ids)
        u = self.recur(x)[0] * m
        return self.pred(torch.cat([x.max(0).values, u.max(0).values, u.sum(0) / m.sum(0)], 1))
state = torch.load('lstm4.pt', map_location='cpu', weights_only=True)
net = Net().eval()
gc.collect()
f = np.load('fold.npy')
mask = np.flatnonzero(f > 0)
idx = np.empty((len(mask), 128), dtype='int32')
with open('idx.bin', 'rb') as file:
    n = 0
    for off in range(0, len(f), 12000):
        a = np.fromfile(file, dtype='int32', count=12000 * 128).reshape(-1, 128)
        b = a[f[off:off + len(a)] > 0]
        idx[n:n + len(b)] = b
        n += len(b)
    assert n == len(mask)
lengths = np.fromfile('len.bin', dtype='int32')[mask]
words = {s.rstrip(b'\n').decode('utf8'): j + 2 for j, s in enumerate(open('vocab.txt', 'rb'))}
import ast
lex = ast.literal_eval(Path('../../r3/jigsaw/language.py').read_text().split('lexicons=', 1)[1].split('# Encoding', 1)[0])

def mapping(groups, replace):
    h = np.arange(net.emb.num_embeddings, dtype='int32')
    for j in groups:
        for token in lex[j].split():
            if token in words:
                h[words[token]] = words.get(replace[j], 1)
    return h
groups = list(range(9))
mapping1 = mapping(groups, ['person', 'person', 'people', 'group', 'group', 'group', 'american', 'american', 'medical'])
mapping2 = mapping(groups, [''] * 9)
mapping3 = mapping(groups, ['woman', 'man', 'straight', 'muslim', 'christian', 'jewish', 'white', 'black', 'physical'])
mapping4 = mapping([12, 16, 17, 18], [''] * 25)

def predict(rows, src, mode):
    output = baseline.copy()
    ids = np.flatnonzero(rows)
    lens = lengths[ids]
    j = 0
    with torch.inference_mode():
        bins = [0, 8, 16, 25, 35, 46, 60, 77, 99, 117, 128]
        for l, r in zip(bins, bins[1:]):
            z = ids[(lens > l) & (lens <= r)]
            if not len(z):
                continue
            for ib in np.array_split(z, max(1, (len(z) + 383) // 384)):
                ib = ib[:]
                k = idx[ib, :lengths[ib].max()]
                if mode == 'rev':
                    k = np.take_along_axis(k, lengths[ib, None] - 1 - np.arange(k.shape[1]), axis=1)
                    k[np.arange(k.shape[1])[None, :] >= lengths[ib, None]] = 0
                elif src is not None:
                    k = src[k]
                t = torch.from_numpy(k.T.copy())
                output[ib] = net(t).numpy()
                j += len(ib)
    assert j == len(ids) and np.isfinite(output).all()
    return output
baseline = np.load('lstm4.npy')
info('begin')
for key, lookup in [('mask', mapping2), ('swap', mapping3), ('neutral', mapping1), ('abuse', mapping4), ('rev', None)]:
    if Path('stopcounter').exists():
        break
    selected = np.ones(len(idx), bool) if lookup is None else np.concatenate([(lookup[x] != x).any(1) for x in np.array_split(idx, 100)])
    out = predict(selected, lookup, key)
    np.save('counter_tmp.npy', out)
    os.replace('counter_tmp.npy', f'counter_{key}.npy')
    info(key, selected.sum())
