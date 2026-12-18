"""Shallow correction trees trained on the complete smoothed Jigsaw Bias AUC."""
import numpy as np
from smooth import Smooth

def train(X, names, coefs, cv, a, eligible, y, g, outside, report):
    import lightgbm as lgb
    cols = [i for i, s in enumerate(names) if 'aux' not in s and (not s.startswith('baseword')) and ('_abs' not in s) and ('_gate' not in s) and (i < 155)]
    cols = [i for i in cols if not names[i].startswith(('word', 'prob', 'pres')) or names[i] in ('word25', 'word26', 'word27', 'word28')]
    chosen = X[:, cols]
    out = {f'tree{k}': np.zeros(len(X)) for k in (14, 38, 70)}
    for fold in range(4):
        tr = (cv != fold) & eligible
        te = cv == fold
        rows = a[tr]
        pred = a[te]
        state = coefs[fold]
        w = np.array(state['weights'])
        inter = state['offset']
        spread = state['spread']
        init = np.concatenate([(r @ w - inter) / spread for r in np.array_split(X[:, :len(w)], 12)])
        order = Smooth(y[tr], g[tr], 0.29)
        hess = np.ones(len(rows)) + 0.7 * y[tr] + 0.8 * g[tr].any(1)
        tx = init[rows]
        n = len(rows)

        def loss(v, d):
            val, grad = order.score(tx + v)
            return (-grad * n * 3.2, hess)
        data = lgb.Dataset(chosen[rows], label=y[tr].astype('int32'), params={'max_bin': 47})
        opts = dict(objective=loss, metric='None', learning_rate=0.09, num_leaves=6, max_depth=4, min_data_in_leaf=213, lambda_l2=115.0, lambda_l1=2.0, max_delta_step=0.55, min_gain_to_split=0.01, feature_fraction=0.82, deterministic=True, num_threads=1, force_col_wise=True, verbosity=-1, boost_from_average=False, max_bin=47, seed=7725 + fold)
        model = lgb.train(opts, data, num_boost_round=70)
        for k in (14, 38, 70):
            q = out['tree' + str(k)]
            q[pred] = init[pred] + model.predict(chosen[pred], num_iteration=k, num_threads=1, raw_score=True)
            for block in np.array_split(outside, 7):
                q[block] += (init[block] + model.predict(chosen[block], num_iteration=k, num_threads=1, raw_score=True)) / 4.0
        report('tree', fold, len(cols))
    return out
