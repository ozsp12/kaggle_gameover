import numpy as np

class Bias:

    def __init__(self, y, g):
        self.y = y
        self.p, self.n = (np.where(y)[0], np.where(~y)[0])
        self.pairs = [(np.where(y & j)[0], np.where(~y & j)[0]) for j in g.T]
        self.den = np.array([[len(pi) * len(ni), len(pi) * (len(self.n) - len(ni)), len(ni) * (len(self.p) - len(pi))] for pi, ni in self.pairs])

    def __call__(self, z):
        v = z.argsort()
        w = z[v]
        ranks = np.empty(len(z), 'int32')
        ranks[v] = np.cumsum(np.r_[True, w[:-1] != w[1:]]) - 1

        def credit(a, b):
            o = np.bincount(b, minlength=len(z))
            return (np.cumsum(o)[a] - 0.5 * o[a]).sum()

        def multiset(a, b):
            return 0.5 * (np.searchsorted(b, a, 'left') + np.searchsorted(b, a, 'right')).sum()
        p = ranks[self.p]
        n = ranks[self.n]
        ncnt = np.bincount(n, minlength=len(z))
        pcnt = np.bincount(p, minlength=len(z))
        neg = np.cumsum(ncnt) - ncnt * 0.5
        pos = len(p) - np.cumsum(pcnt) + 0.5 * pcnt
        overall = neg[p].sum() / (len(p) * len(n))
        vals = []
        for pi, ni in self.pairs:
            base = multiset(ranks[pi], np.sort(ranks[ni]))
            vals.append([base, neg[ranks[pi]].sum() - base, pos[ranks[ni]].sum() - base])
        return float((overall + np.mean((np.array(vals) / self.den) ** (-5.0), axis=0).__pow__(-0.2).sum()) / 4.0)
