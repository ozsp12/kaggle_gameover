import torch, time, numpy as np, sys, os, resource
from torch import nn
from torch.nn import functional as F
from pathlib import Path
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(57311)
tic = time.time()

def info(*a):
    print(*a, round(time.time() - tic, 2), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)

class CNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.frozen = nn.Embedding.from_pretrained(torch.from_numpy(vec), freeze=True, padding_idx=0)
        self.learn = nn.Embedding(40000, 12, padding_idx=0)
        nn.init.zeros_(self.learn.weight)
        self.proj = nn.Linear(112, 40)
        self.context = nn.Linear(80, 48)
        self.readout = nn.Sequential(nn.BatchNorm1d(136), nn.Dropout(0.25), nn.Linear(136, 72), nn.SiLU(), nn.BatchNorm1d(72), nn.Dropout(0.2), nn.Linear(72, 8))

    def forward(self, t):
        mask = (t != 0).unsqueeze(2)
        v = torch.cat([self.frozen(t), self.learn(t.masked_fill(t >= 40000, 1)) * 3.0], dim=2)
        s = F.silu(self.proj(v)) * mask
        p = F.pad(s[:, :, :20], (0, 0, 1, 1))
        u = F.silu(self.context(torch.cat((p[:, :-2], s, p[:, 2:]), 2))) * mask
        return self.readout(torch.cat([s.max(1)[0], u.max(1)[0], u.sum(1) / mask.sum(1)], 1))

class NgramNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.vocab = nn.Embedding(102000, 32, sparse=True, padding_idx=0)
        self.bigrams = nn.Embedding(524289, 8, sparse=True, padding_idx=0)
        self.readout = nn.Sequential(nn.BatchNorm1d(81), nn.Dropout(0.16), nn.Linear(81, 64), nn.SiLU(), nn.Dropout(0.18), nn.Linear(64, 8))
        for m in [self.vocab, self.bigrams]:
            nn.init.normal_(m.weight, 0, 0.01)
            m.weight.data[0].zero_()

    def forward(self, idx):
        lengths = idx.ne(0).sum(1, keepdim=True).float()
        w = F.pad(idx[:, :-1], (1, 0))
        h = idx * 613849 + w * 783941
        h = (h ^ h >> 14) * 178927
        g = ((h & 524287) + 1).masked_fill(idx == 0, 0)
        a = self.vocab(idx)
        b = self.bigrams(g)
        den = lengths.sqrt()
        feats = [a.sum(1) / den, a.max(1).values, b.sum(1) / den, b.max(1).values, torch.log(lengths)]
        return self.readout(torch.cat(feats, 1))
if sys.argv[1] == 'cnn':
    vec = np.empty((101862, 100), 'float32')
    source = '../../r2/jigsaw/nn2.npy'
    net = CNN()
    net.load_state_dict(torch.load('../../r2/jigsaw/net2.pt', weights_only=True, map_location='cpu'))
else:
    source = '../../r2/jigsaw/dan1.npy'
    net = NgramNet()
    net.load_state_dict(torch.load('../../r2/jigsaw/dan1.pt', weights_only=True, map_location='cpu'))
net.eval()
