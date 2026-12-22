"""Temporal invariance test for LightGBM features.

Run from the original experiment root with python src/causality_check.py.
The program uses only training data, calendar and prices. It neither reads test sales,
changes the original data nor trains the model. It checks whether specific perturbations
of sales after the cutoff alter features or scaling. This is not a general proof of
absence of leakage or of causality.
"""
import hashlib
from unittest.mock import patch

import bottomup as model
import numpy as np
import pandas as pd


def signature(a):
    a = np.ascontiguousarray(a)
    return a.shape, a.dtype.str, hashlib.sha256(a).digest()


def snapshot(y, meta, cal, prices, weeks, cut, training=False):
    """Evaluate a single origin with the original feature_blocks implementation.

    The generator selects weekly training origins and adds a final origin for
    the 28-day forecast. To isolate an origin without changing calculations,
    replace only the in-memory training dates. The final origin is determined
    by the number of known days. In the training test we also check that the
    perturbation changes the selected labels.
    """
    t = model.T if training else cut
    h = model.H
    schedule = (t - h - 7 * 93, t - h + 1, 7)
    if training:
        assert cut in range(*schedule)

    def select_origin(*args):
        if args == schedule:
            return [cut] if training else []
        return range(*args)

    signatures = []
    with patch.object(model, 'T', t), patch.object(model, 'range', select_origin, create=True):
        blocks = model.feature_blocks(y, meta, cal, prices, weeks)
        try:
            for day in range(1 if training else h):
                future, names, x, base, value = next(blocks)
                assert future == (not training)
                assert len(names) == x.shape[1] == 42
                if future:
                    assert x.shape[0] == len(meta)
                    assert np.all(x[:, names.index('horizon')] == day + 1)
                signatures.append((names, signature(x), signature(base), signature(value)))
        finally:
            blocks.close()
    return signatures


def main():
    t, h = model.T, model.H
    train = pd.read_csv(model.D / 'sales_train_evaluation.csv',
                        dtype={f'd_{i}': 'int16' for i in range(1, t + 1)})
    assert train.columns[5:].tolist() == [f'd_{i}' for i in range(1, t + 1)]
    meta = train.iloc[:, :5].copy()
    y = np.ascontiguousarray(train.iloc[:, 5:].values)
    del train
    assert y.shape == (30490, t)
    cal = pd.read_csv(model.D / 'calendar.csv').iloc[:t + h]
    prices, weeks = model.prices(meta, cal)
    missing = (~np.isfinite(prices[:, weeks[t:t + h]])).sum()
    print(f'Missing prices in final horizon: {missing} of {h*len(meta)}.')
    assert missing == 0
    assert np.argmax(np.isfinite(prices), axis=1).max() <= weeks[t - 1]
    for cut, fill in [(t - h - 7*93, 0), (t - h, 1000), (t, 1000)]:
        # At the final cutoff, adding 28 artificial columns is the only way to
        # perturb future sales because training ends on day 1941.
        altered = np.full((len(y), t + h), fill, dtype=y.dtype)
        altered[:, :cut] = y[:, :cut]
        for training in ([True, False] if cut < t else [False]):
            args = (meta, cal, prices, weeks, cut, training)
            reference = snapshot(y, *args)
            changed = snapshot(altered, *args)
            for a, b in zip(reference, changed, strict=True):
                assert a[:3] == b[:3], f'Feature or scale discrepancy after d_{cut}'
                # In training, value is the label; in forecasting, it is the price mask.
                assert (a[3] != b[3]) == training
            stage = 'training, labels changed' if training else 'forecast, 28 horizons'
            print(f'PASS d_{cut} ({stage}), 42 identical features and identical scaling.')
        del altered


if __name__ == '__main__':
    main()
