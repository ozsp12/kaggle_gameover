"""Holdout-text-only predictions. Sentence scores recover missing middle for long inputs and isolate reported speech."""
from newengines import net, info, np, torch, time, source, sys
from pathlib import Path
import ast
f = np.load('fold.npy')
ids = np.load('ids.npy')[f > 0]
assert np.array_equal(ids, np.fromfile('segid.bin', 'int32'))
z = np.fromfile('segments.bin', 'int32')
j, start, end = np.fromfile('ranges.bin', 'int32').reshape(-1, 3).T
assert j.max() + 1 == len(ids)
length = end - start
assert length.min() > 0 and length.max() <= 82
total = np.add.reduceat(length, np.where(start == 0)[0])
assert sum(total) == len(z)
off = np.r_[0, np.cumsum(total)[:-1]]
idx = off[j] + start
assert np.all(idx[1:] == idx[:-1] + length[:-1])
ng = np.bincount(j, minlength=len(ids))
vocab = {s.rstrip(b'\n').decode('utf8'): i + 2 for i, s in enumerate(open('vocab.txt', 'rb'))}
lex = ast.literal_eval(Path('../../r3/jigsaw/language.py').read_text().split('lexicons=', 1)[1].split('# Encoding', 1)[0])

def signal(words):
    table = np.zeros(101862, 'int8')
    for w in words:
        if w in vocab:
            table[vocab[w]] = 1
    return np.maximum.reduceat(table[z], idx).astype(bool)
quotes = signal(['"', '“', '”'])
markers = signal(' '.join(lex[:9]).split())
mention = signal(lex[9].split())
allpred = np.load(source)
sentence = allpred[j, :2].copy()
full = allpred[:, :2].copy()

def infer(offset, ll, rows, out):
    with torch.inference_mode():
        for l in range(0, ll.max(), 12):
            valid = rows[(ll[rows] > l) & (ll[rows] <= l + 12)]
            if not len(valid):
                continue
            for ib in np.array_split(valid, (len(valid) + 383) // 384):
                t = ll[ib]
                u = np.arange(t.max())[None, :]
                k = z[np.minimum(offset[ib, None] + u, len(z) - 1)]
                k[u >= t[:, None]] = 0
                out[ib] = net(torch.from_numpy(k.copy())).numpy()[:, :2]
info('sentences', len(j), len(total), ng.max(), total.max())
infer(idx, length, np.where(ng[j] > 1)[0], sentence)
info('phrases done')
infer(off, total, np.where(total > 128)[0], full)
info('full done')
a = 0.7 * sentence[:, 0] + 0.3 * sentence[:, 1]
b = 0.7 * full[:, 0] + 0.3 * full[:, 1]

def reduce(v):
    return np.maximum.reduceat(v, np.flatnonzero(start == 0))

def select(m):
    h = reduce(np.where(m, a, -100000.0))
    return np.where(h < -1000.0, b, h)
features = [full[:, 0], full[:, 1], reduce(a), select(~quotes), select(quotes), select(mention), select(markers), select(~markers), np.add.reduceat(a, np.flatnonzero(start == 0)) / ng, a[np.flatnonzero(start == 0)], a[np.cumsum(ng) - 1], np.log(ng), np.log(total)]
q = np.column_stack(features).astype('float32')
assert np.isfinite(q).all()
np.save('seg_' + sys.argv[1] + '.npy', q)
info('done', q.shape)
