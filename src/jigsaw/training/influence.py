"""Paired first-order sandwich standard error clustered by normalized identical comment.
Treat predictions as fixed. This describes sensitivity to independent comment clusters.
It does not incorporate selection or model-fit uncertainty.
"""
import numpy as np
from scipy.stats import norm

def influence(y, g, p):

    def pair(mask):
        ip = np.flatnonzero(mask & y)
        in_ = np.flatnonzero(mask & ~y)
        x = p[ip]
        q = p[in_]
        a = np.sort(x)
        b = np.sort(q)
        wx = (np.searchsorted(b, x, 'left') + np.searchsorted(b, x, 'right')) * 0.5 / len(q)
        wn = 1.0 - (np.searchsorted(a, q, 'left') + np.searchsorted(a, q, 'right')) * 0.5 / len(x)
        v = wx.mean()
        assert abs(v - wn.mean()) < 1e-11
        h = np.zeros(len(y))
        h[ip] = (wx - v) / len(x)
        h[in_] = (wn - v) / len(q)
        assert abs(h.sum()) < 1e-12
        return (v, h)
    value, h = pair(np.ones(len(y), bool))
    for subsets in [g.T, g.T == y, g.T != y]:
        vals, grad = zip(*(pair(mask) for mask in subsets))
        x = np.array(vals)
        m = np.mean(x ** (-5)) ** (-0.2)
        value += m
        h += (m / x) ** 6 / len(x) @ np.array(grad)
    return (value / 4.0, h / 4.0)

def compare(y, g, p5, p4, clusters):
    s5, h5 = influence(y, g, p5)
    s4, h4 = influence(y, g, p4)
    u = np.bincount(clusters, weights=h5 - h4)
    k = len(u)
    se = np.sqrt(np.sum(u ** 2) * k / (k - 1))
    d = s5 - s4
    return dict(r5=s5, r4=s4, difference=d, se=se, lower=d - norm.ppf(0.975) * se, upper=d + norm.ppf(0.975) * se, clusters=k)

def verify():
    r = np.random.default_rng(999)
    n = 350
    y = r.random(n) < 0.31
    g = r.random((n, 9)) < 0.27
    z = r.integers(0, 18, size=n).astype(float)
    value, h = influence(y, g, z)

    def weighted(w):

        def pair(mask):
            a = mask & y
            b = mask & ~y
            delta = z[a, None] - z[b][None, :]
            return w[a] @ ((delta > 0).astype(float) + 0.5 * (delta == 0)) @ w[b] / (w[a].sum() * w[b].sum())
        s = pair(np.ones(n, bool))
        for masks in (g.T, g.T == y, g.T != y):
            s += np.mean(np.array([pair(m) for m in masks]) ** (-5.0)) ** (-0.2)
        return s * 0.25
    assert abs(value - weighted(np.ones(n))) < 1e-12
    eps = 1e-05
    for j in range(8):
        direction = r.normal(size=n)
        direct = (weighted(1.0 + eps * direction) - weighted(1.0 - eps * direction)) / (2 * eps)
        assert abs(h @ direction - direct) < 1e-08
    print('ok', value)
if __name__ == '__main__':
    verify()
