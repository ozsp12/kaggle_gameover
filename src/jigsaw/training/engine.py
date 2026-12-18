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
