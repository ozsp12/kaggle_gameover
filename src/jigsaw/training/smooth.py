"""Direct smoothed analogue of the complete Jigsaw Bias AUC objective.
Scores are standardized to remove monotonic changes of scale. All positive-negative
pairs are integrated over linearly interpolated histograms. We differentiate
both the AUC integrals and all three power means without stochastic pair draws.
"""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize

class Smooth:

    def __init__(self, y, g, sigma=0.3, l=8.0, bins=401):
        self.l = l
        self.nb = bins
        self.step = 2 * l / (bins - 1)
        centers = np.linspace(-l, l, bins)
        self.K = ndtr((centers[:, None] - centers[None, :]) / sigma)
        self.ix = []
        b = g.shape[1] + 1
        for pos in (y, ~y):
            self.ix.append(np.flatnonzero(pos))
            self.ix.extend((np.flatnonzero(pos & mask) for mask in g.T))
        u = np.eye(b)
        all_ = u[:1]
        sub = u[1:]
        bg = all_ - sub
        A = np.vstack((all_, sub, sub, bg))
        B = np.vstack((all_, sub, bg, sub))
        counts = np.array(list(map(len, self.ix)))
        self.pos = A / (A @ counts[:b])[:, None]
        self.neg = B / (B @ counts[b:])[:, None]
        self.b = b
        self.sizes = counts

    def score(self, z):
        b = self.b
        nb = self.nb
        spread = np.sqrt(np.var(z) + 1e-08)
        q = (z - z.mean()) / spread
        raw = (q + self.l) / self.step
        ix = np.clip(raw, 0, nb - 1.000001)
        a = ix.astype('i')
        w = ix - a
        rows = np.empty((2 * b, nb))
        for j, t in enumerate(self.ix):
            vals = a[t]
            v = w[t]
            rows[j] = np.bincount(vals, 1 - v, minlength=nb) + np.bincount(vals + 1, v, minlength=nb)
        P = self.pos @ rows[:b]
        N = self.neg @ rows[b:]
        dP = N @ self.K.T
        dN = P @ self.K
        terms = (P * dP).sum(1)
        v = terms[1:].reshape(3, b - 1)
        m = np.mean(v ** (-5.0), axis=1) ** (-0.2)
        value = (terms[0] + m.sum()) * 0.25
        factors = np.r_[1.0, ((m[:, None] / v) ** 6 / (b - 1)).ravel()] * 0.25
        gradH = np.vstack([self.pos.T @ (factors[:, None] * dP), self.neg.T @ (factors[:, None] * dN)])
        diff = np.diff(gradH, axis=1) / self.step
        grad = np.zeros(len(q))
        for j, t in enumerate(self.ix):
            grad[t] += diff[j, a[t]]
        grad[(raw <= 0) | (raw >= nb - 1)] = 0.0
        grad = (grad - grad.mean() - q * np.mean(q * grad)) / spread
        return (value, grad)

    def solve(self, X, init, penalty=0.01, it=36):

        def obj(w):
            val, grad = self.score(X @ w)
            delta = w - init
            return (-val + penalty * 0.5 * (delta @ delta), -X.T @ grad + penalty * delta)
        res = minimize(obj, init, method='L-BFGS-B', jac=True, options=dict(maxiter=it, ftol=5e-10, gtol=1e-06, maxls=12))
        assert np.isfinite(res.x).all() and np.isfinite(res.fun)
        return (res.x, res.nit, -res.fun)
if __name__ == '__main__':
    from auc import Bias
    r = np.random.default_rng(520)
    n = 2500
    y = r.random(n) < 0.23
    g = r.random((n, 9)) < 0.2
    z = r.normal(size=n) + y * 0.5
    m = Smooth(y, g, 0.25)
    v, grad = m.score(z)
    for _ in range(10):
        h = r.normal(size=n)
        eps = 1e-08
        direct = (m.score(z + eps * h)[0] - m.score(z - eps * h)[0]) / (2 * eps)
        assert abs(grad @ h - direct) < 1e-07, (grad @ h, direct)
    z = r.integers(0, 10, n).astype(float)
    from scipy.special import ndtr
    z0 = (z - z.mean()) / z.std()

    def wins(u, v):
        return ndtr((z0[u, None] - z0[v][None, :]) / 0.25).mean()
    exact = np.array([[wins(y & h, ~y & h), wins(y & h, ~y & ~h), wins(y & ~h, ~y & h)] for h in g.T])
    expected = (wins(y, ~y) + (np.mean(exact ** (-5.0), axis=0) ** (-0.2)).sum()) * 0.25
    chk = Smooth(y, g, 0.25)
    error = abs(expected - chk.score(z)[0])
    assert error < 0.0001
    print('ok', error, expected)
