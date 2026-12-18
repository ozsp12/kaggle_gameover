"""Recompute M5 private WRMSSE independently from the exported CSV and raw data.

Run with python src/check.py from the project directory. This audit uses neither
precomputed scales nor the organizer's weights. Reference scores come from
Mcompetitions/M5-methods, Scores and Ranks.xlsx, Accuracy-Top50 (AL), row 3.
"""
import os
from pathlib import Path
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LEVELS = (
    (), ("state_id",), ("store_id",), ("cat_id",), ("dept_id",),
    ("state_id", "cat_id"), ("state_id", "dept_id"),
    ("store_id", "cat_id"), ("store_id", "dept_id"),
    ("item_id",), ("item_id", "state_id"), ("item_id", "store_id"),
)
SIZES = (1, 3, 10, 3, 7, 9, 21, 30, 70, 3049, 9147, 30490)
WINNER = [
    0.198935149916345, 0.309739475989157, 0.399693769904368, 0.276639700972475,
    0.365071405165129, 0.389643836526226, 0.474134259572812, 0.479939496981268,
    0.572788660887298, 0.965581328536743, 0.928930792468259, 0.884160439512289,
]
HISTORY = [f"d_{i}" for i in range(1, 1942)]
TEST = [f"d_{i}" for i in range(1942, 1970)]
FORECAST = [f"F{i}" for i in range(1, 29)]


def read_sales(archive, basename, **options):
    member, = [n for n in archive.namelist() if Path(n).name == basename]
    with archive.open(member) as stream:
        return pd.read_csv(stream, **options)


def revenues(archive, ids, past):
    """Return cents earned per item and store over the last four training weeks."""
    calendar = read_sales(archive, "calendar.csv").set_index("d")
    weeks = calendar.loc[HISTORY[-28:], "wm_yr_wk"].to_numpy()
    member, = [n for n in archive.namelist() if Path(n).name == "sell_prices.csv"]
    with archive.open(member) as stream:
        prices = pd.concat(
            chunk.loc[chunk.wm_yr_wk.isin(weeks)].copy()
            for chunk in pd.read_csv(stream, chunksize=250000)
        )
    grid = prices.pivot(index=["item_id", "store_id"], columns="wm_yr_wk", values="sell_price")
    grid = grid.reindex(pd.MultiIndex.from_frame(ids[["item_id", "store_id"]]))
    rate = grid.loc[:, weeks].to_numpy()
    units = past[:, -28:]
    assert not ((units > 0) & ~np.isfinite(rate)).any(), "Missing price for a sale"
    cents = np.rint(np.nan_to_num(rate) * 100).astype(np.int64)
    return np.sum(units * cents, axis=1)


def align(data, ids, columns):
    assert data.id.is_unique and set(data.id) == set(ids.id)
    values = data.set_index("id").loc[ids.id, columns].to_numpy(dtype=np.float64)
    assert values.shape == (30490, 28) and np.isfinite(values).all() and values.min() >= 0
    return values


def evaluate():
    with ZipFile(DATA / "kaggle.zip") as z:
        sales = read_sales(z, "sales_train_evaluation.csv", dtype=dict.fromkeys(HISTORY, np.int16))
        ids = sales.iloc[:, :6].copy()
        assert ids.id.is_unique and len(ids) == 30490
        past = np.ascontiguousarray(sales[HISTORY].to_numpy())
        del sales
        revenue = revenues(z, ids, past)
    with ZipFile(DATA / "m5.zip") as z:
        actual = read_sales(z, "sales_test_evaluation.csv")
    actual["id"] = actual.item_id + "_" + actual.store_id + "_evaluation"
    y = align(actual, ids, TEST)
    winner = pd.read_csv(DATA / "winner.zip")
    submitted = pd.read_csv(ROOT / "results" / "M5_previsoes.csv")
    guesses = [
        align(submitted, ids, FORECAST),
        align(winner.loc[winner.id.str.endswith("_evaluation")], ids, FORECAST),
        np.tile(past[:, -7:], (1, 4)).astype(np.float64),
    ]
    # The NPZ stores arrays in training order, without a separate ID column.
    # Confirm alignment via the exported, ID-bearing hybrid forecast.
    with np.load(ROOT / "results" / "forecasts.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(z["hybrid"], guesses[0], atol=5.1e-11, rtol=0)
        for name in ["bottomup", "half"]:
            other = z[name]
            assert other.shape == y.shape and np.isfinite(other).all() and other.min() >= 0
            guesses.append(other)
    print("Level   Series       Forecast          YJ_STU          sNaive        BottomUp            Half")
    scores = []
    for level, (keys, n) in enumerate(zip(LEVELS, SIZES), 1):
        codes = ids.groupby(list(keys)).ngroup().to_numpy() if keys else np.zeros(len(ids), dtype=int)
        order = np.argsort(codes, kind="stable")
        start = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1]
        assert len(start) == n

        def aggregate(x, dtype):
            return np.add.reduceat(x[order], start, axis=0, dtype=dtype)

        weights = aggregate(revenue, np.int64) / revenue.sum()
        # The increment into the first nonzero observation is excluded. Compute
        # each series separately so the complete difference matrix is never held.
        train = aggregate(past, np.int32)
        scale = np.empty(n)
        for j, series in enumerate(train):
            first = np.argmax(series != 0)
            change = np.diff(series[first:].astype(np.float64))
            scale[j] = np.dot(change, change) / len(change)
        del train
        assert (scale > 0).all() and np.isclose(weights.sum(), 1)
        row = []
        for pred in guesses:
            error = aggregate(pred - y, np.float64)
            row.append(np.dot(weights, np.sqrt(np.mean(error**2, axis=1) / scale)))
        print(f"{level:5} {n:8}", *(f"{x:15.10f}" for x in row))
        scores.append(row)
    avg = np.mean(scores, axis=0)
    print(f"Total {sum(SIZES):8}", *(f"{x:15.10f}" for x in avg))
    np.testing.assert_allclose(np.array(scores)[:, 1], WINNER, atol=1e-7, rtol=0)
    np.testing.assert_allclose(avg[2], 0.8470173528438624, atol=1e-7, rtol=0)
    print(f"Relative difference vs YJ_STU: {100 * (avg[0] / avg[1] - 1):+.5f}%")


if __name__ == "__main__":
    evaluate()
