import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

def score(y, groups, p, check=False):

    def auc(mask):
        v = p[mask]
        z = y[mask]
        n = z.sum()
        r = rankdata(v)
        out = (r[z].sum() - n * (n + 1) * 0.5) / (n * (len(z) - n))
        if check:
            assert abs(roc_auc_score(z, v) - out) < 1e-11
        return out
    table = np.array([[auc(g), auc(g != y), auc(g == y)] for g in groups.T])
    means = [auc(slice(None))] + list(np.mean(table ** (-5.0), 0) ** (-0.2))
    return (float(np.mean(means)), list(map(float, means)))
