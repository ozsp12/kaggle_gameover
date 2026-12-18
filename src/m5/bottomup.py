"""M5 direct global model, fixed 28 day horizon. Run from project root.

No holdout files or competing predictions are used. Time indices are zero
based and origin denotes the first unobserved date at each training example.
"""

import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["OMP_NUM_THREADS"] = "4"
from pathlib import Path
from time import monotonic
import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.ndimage import uniform_filter1d

D = Path("data")
OUT = Path("cache")
H = 28
T = 1941
START = monotonic()


def log(*args):
    print(round(monotonic() - START, 1), *args, flush=True)


def prices(meta, cal):
    """Map the known weekly price schedule to a row, week matrix."""
    pr = pd.read_csv(D / "sell_prices.csv", dtype={"sell_price": "float32"})
    sid = pd.Index(meta.store_id.unique()).get_indexer(pr.store_id)
    pid = pd.Index(meta.item_id.unique()).get_indexer(pr.item_id)
    wid, weeks = pd.factorize(cal.wm_yr_wk)
    wk = weeks.get_indexer(pr.wm_yr_wk)
    ok = wk >= 0
    z = np.full((len(meta), len(weeks)), np.nan, np.float32)
    z[(sid[ok] * meta.item_id.nunique() + pid[ok]), wk[ok]] = pr.sell_price.values[ok]
    return z, wid


def design(cal, state):
    """Store-state-specific weekly, benefit, pay-cycle and event variables."""
    date = pd.to_datetime(cal.date)
    dow = date.dt.dayofweek.to_numpy()
    dom = date.dt.day.to_numpy()
    snap = cal["snap_" + state].to_numpy()
    design = [
        np.eye(7)[dow],
        2 * snap[:, None],
        np.eye(7)[dow] * snap[:, None],
        np.eye(31)[dom - 1],
        (dom == date.dt.days_in_month.to_numpy())[:, None],
        (dom <= 5)[:, None],
        (dom <= 10)[:, None],
        (dom <= 15)[:, None],
    ]
    for event in [
        "MemorialDay",
        "Father's day",
        "Mother's day",
        "LaborDay",
        "IndependenceDay",
        "Christmas",
        "NewYear",
        "Thanksgiving",
        "Easter",
        "SuperBowl",
        "MartinLutherKingDay",
        "PresidentsDay",
        "Halloween",
        "ValentinesDay",
    ]:
        days = np.flatnonzero((cal.event_name_1 == event) | (cal.event_name_2 == event))
        offsets = np.arange(-2, 2)
        flag = (np.arange(len(cal))[:, None, None] == days[None, :, None] + offsets).any(axis=1)
        design.append(flag * np.array([1.0, 1.45, 2.0, 1.2]))
    return np.column_stack(design).astype(float)


def calendar_factors(origin, designs, group_state, totals):
    """Fit each department-store calendar regression on observed dates only.

    Subtract a local 57-day mean from both the log total and design columns
    to remove gradual changes in store volumes. Regularization stabilizes
    coefficients with few examples, particularly national holidays.
    """
    start = max(0, origin - 1460)
    n = origin - start
    w = 0.5 ** (np.arange(n - 1, -1, -1) / 670)
    factors = np.empty((len(totals), origin + H), dtype=np.float32)
    for state, x in designs.items():
        mask = group_state == state
        yy = np.log(np.maximum(totals[mask, start:origin].T, 1))
        # Limit the influence of store closures.
        yy = np.maximum(yy, uniform_filter1d(yy, 57, axis=0) - 0.85)
        xs = x[start:origin]
        a = xs - uniform_filter1d(xs, 57, axis=0)
        b = yy - uniform_filter1d(yy, 57, axis=0)
        aw = a.T * w
        coef = np.linalg.solve(aw @ a + 3.0 * np.eye(a.shape[1]), aw @ b)
        profile = np.exp(x[: origin + H] @ coef)
        factors[mask] = (profile / profile[start:origin].mean(axis=0)).T
    return factors


def feature_blocks(y, meta, cal, price, weeks):
    rng = np.random.default_rng(20260522)
    n, m = len(y), meta.item_id.nunique()
    row = np.arange(n)
    items = row % m
    store = row // m
    state, states = pd.factorize(meta.state_id)
    dep = pd.factorize(meta.dept_id)[0]
    group = store * (dep.max() + 1) + dep
    group_state = np.empty(group.max() + 1, object)
    group_state[group] = meta.state_id.values
    totals = np.stack([y[group == g].sum(0) for g in range(group.max() + 1)])
    designs = {s: design(cal, s) for s in states}
    snap = np.stack([cal["snap_" + s].values for s in states])
    dom = pd.to_datetime(cal.date).dt.day.to_numpy()
    first_price = np.argmax(np.isfinite(price), axis=1)
    # One randomly chosen day per row and per weekly origin for training.
    # At the final origin every row receives all 28 daily predictions.
    origins = list(range(T - H - 7 * 93, T - H + 1, 7)) + [T]
    for it, o in enumerate(origins):
        profile = calendar_factors(o, designs, group_state, totals)
        hist = y[:, o - 364 : o]
        h = hist / profile[group, o - 364 : o]
        grouped = h.reshape(-1, m, 364).mean(axis=0)
        # Past-only local sales rates.
        avg = {k: h[:, -k:].mean(1) for k in (7, 14, 28, 56, 112, 182, 364)}
        ag = {k: grouped[:, -k:].mean(1) for k in (14, 28, 56, 112, 182)}
        scale = 0.35 * avg[28] + 0.35 * avg[56] + 0.2 * avg[112] + 0.1 * avg[182] + 0.04
        nz = hist[:, -56:] > 0
        gaps = np.where(nz.any(1), nz[:, ::-1].argmax(1), 56)
        nzrate = (hist[:, -112:] > 0).mean(1)
        lag = h.reshape(n, 52, 7)
        lag_global = grouped.reshape(m, 52, 7)
        dow_avg = {k: lag[:, -k:].mean(1) for k in (8, 26, 52)}
        dow_global = lag_global[:, -26:].mean(1)
        years = y[:, o - 420 : o - 308] / profile[group, o - 420 : o - 308]
        yearly_group = years.reshape(-1, m, 112).mean(0)
        annual_old = years[:, :56].mean(1)
        annual_new = years[:, 56:84].mean(1)
        old_g = yearly_group[:, :56].mean(1)
        new_g = yearly_group[:, 56:84].mean(1)
        old2 = (
            (y[:, o - 784 : o - 700] / profile[group, o - 784 : o - 700]).reshape(-1, m, 84).mean(0)
        )
        wk = weeks[o - 1]
        prior = price[:, wk - 7 : wk + 1]
        ref = np.nansum(prior, 1) / np.maximum(1, np.isfinite(prior).sum(1))
        last_pr = price[:, wk]
        # A regularized estimate of extra sensitivity to benefit days.
        sn_days = snap[state, o - 182 : o].astype("float32")
        sn_avg = (h[:, -182:] * sn_days).sum(1)
        sn_ratio = (sn_avg + 20) / (sn_days.sum(1) * avg[182] + 20)
        prev_avg = h[:, -112:-28].mean(1)
        max56 = hist[:, -56:].max(1)
        std56 = h[:, -56:].std(1)
        static = dict(
            store=store,
            dept=dep,
            state=state,
            scale=scale,
            mean7=avg[7],
            mean28=avg[28],
            mean112=avg[112],
            mean364=avg[364],
            gap=gaps,
            nonzero=nzrate,
            nonzero28=nz[:, -28:].mean(1),
            peak=max56,
            sd=std56,
            momentum7=(avg[7] + 0.2) / (scale + 0.2),
            momentum14=(avg[14] + 0.2) / (avg[56] + 0.2),
            momentum28=(avg[28] + 0.1) / (prev_avg + 0.1),
            momentum56=(avg[56] + 0.1) / (avg[182] + 0.1),
            net_mean=ag[56][items],
            net14=((ag[14] + 0.1) / (ag[56] + 0.1))[items],
            net28=((ag[28] + 0.1) / (ag[112] + 0.1))[items],
            net56=((ag[56] + 0.1) / (ag[182] + 0.1))[items],
            share=(avg[56] + 0.1) / (ag[56][items] + 0.1),
            age=wk - first_price,
            seasonal=(annual_new + 0.3) / (annual_old + 0.3),
            net_seasonal=((new_g + 0.1) / (old_g + 0.1))[items],
            net_seasonal2=((old2[:, 56:].mean(1) + 0.2) / (old2[:, :56].mean(1) + 0.2))[items],
            benefit_response=sn_ratio,
        )
        for day in range(H if o == T else 1):
            k = np.full(n, day) if o == T else rng.integers(0, H, n)
            d = o + k
            wd = k % 7
            pr = price[row, weeks[d]]
            effect = profile[group, d]
            base = scale * effect
            same = {r: dow_avg[r][row, wd] for r in dow_avg}
            sn = snap[state, d]
            features = dict(
                **static,
                horizon=k + 1,
                dow=wd,
                dom=dom[d],
                snap=sn,
                snap_interaction=np.where(sn, sn_ratio, 1.0),
                calendar=effect,
                price=pr,
                discount=pr / np.maximum(ref, 0.01),
                price_lag=pr / last_pr,
                dow_rate=same[8],
                dow8=(same[8] + 0.6) / (avg[56] + 0.6),
                dow26=(same[26] + 0.25) / (avg[182] + 0.25),
                dow52=(same[52] + 0.2) / (avg[364] + 0.2),
                dow_global=(dow_global[items, wd] + 0.1) / (ag[182][items] + 0.1),
                annual_week=(yearly_group[items, 56 + k] + 0.4) / (old_g[items] + 0.4),
            )
            x = np.column_stack([v.astype(np.float32, copy=False) for v in features.values()])
            if o == T:
                yield True, list(features), x, base, np.isfinite(pr)
            else:
                ok = np.isfinite(pr) & (wk >= first_price)
                # Poisson with offset: normalized counts, exposure as weight.
                yield False, list(features), x[ok], base[ok], y[row, d][ok]
        if it % 20 == 0:
            log("Built origin", o)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(
        D / "sales_train_evaluation.csv", dtype={f"d_{i}": "int16" for i in range(1, T + 1)}
    )
    meta = df.iloc[:, :5].copy()
    y = np.ascontiguousarray(df.iloc[:, 5:].values)
    del df
    assert y.shape == (30490, T)
    assert np.array_equal(meta.item_id, np.tile(meta.item_id.unique(), 10))
    assert np.array_equal(meta.store_id, np.repeat(meta.store_id.unique(), 3049))
    cal = pd.read_csv(D / "calendar.csv").iloc[: T + H]
    assert pd.Timestamp(cal.date.iloc[T]).dayofweek == 0
    pr, weeks = prices(meta, cal)
    gc.collect()
    log("Read sales and prices")
    matrices, targets, weights, future, exposures = [], [], [], [], []
    for obs, cols, x, base, v in feature_blocks(y, meta, cal, pr, weeks):
        if obs:
            future.append(x)
            exposures.append(base * v)
        else:
            matrices.append(x)
            targets.append(v / base)
            weights.append(base)
    del y, pr
    X = np.concatenate(matrices)
    del matrices
    gc.collect()
    log("Training", X.shape)
    train = lgb.Dataset(
        X,
        label=np.concatenate(targets),
        weight=np.concatenate(weights),
        feature_name=cols,
        categorical_feature=["store", "dept", "state", "dow"],
    )
    del X, targets, weights
    params = dict(
        objective="poisson",
        learning_rate=0.072,
        num_leaves=63,
        max_bin=127,
        min_data_in_leaf=550,
        lambda_l2=2.0,
        feature_fraction=0.82,
        bagging_fraction=0.78,
        bagging_freq=1,
        num_threads=4,
        seed=9203,
        force_col_wise=True,
        deterministic=True,
        verbosity=-1,
    )

    def progress(env):
        if (env.iteration + 1) % 50 == 0:
            log("Trees", env.iteration + 1)

    model = lgb.train(params, train, num_boost_round=320, callbacks=[progress])
    result = np.column_stack(
        [model.predict(x, num_threads=4) * b for x, b in zip(future, exposures)]
    )
    assert result.shape == (30490, 28) and np.isfinite(result).all() and (result >= 0).all()
    np.save(OUT / "bottomup.npy", result)
    log("Forecast totals", np.rint(result.sum(axis=0)).astype(int))


if __name__ == "__main__":
    main()
