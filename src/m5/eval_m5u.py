"""Score the locked M5 quantile arrays on the 28 evaluation days."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

from fit import Q, aggregates, ids, root, train
import numpy as np
import pandas as pd


def frozen_targets():
    for line in Path("frozen.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed after the forecast was sealed: {name}")
    with ZipFile(root / "data/m5.zip") as archive:
        with archive.open("sales_test_evaluation.csv") as stream:
            test = pd.read_csv(stream)
    if not test.iloc[:, :5].equals(ids) or test.shape != (30490, 33):
        raise ValueError("Evaluation identifiers or dimensions do not match training")
    return test.iloc[:, 5:].to_numpy()


def metric(matrix, weights, forecast, truth):
    """Return nine revenue-weighted scaled pinball losses for a hierarchy level."""
    parts = []
    revenue = weights.Dollar_Sales.to_numpy()
    for start in range(0, matrix.shape[0], 600):
        rows = slice(start, start + 600)
        history = matrix[rows] @ train
        first = (history > 0).argmax(1)
        increments = np.abs(np.diff(history, axis=1))
        # Omit all changes up to and including the first sale.
        keep = np.arange(history.shape[1] - 1)[None, :] >= first[:, None]
        scale = (increments * keep).sum(1) / (history.shape[1] - 1 - first)
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid demand scale")
        residual = (matrix[rows] @ truth)[:, :, None] - forecast[rows]
        loss = np.maximum(Q * residual, (Q - 1) * residual).mean(1)
        parts.append(((revenue[rows] / revenue.sum()) / scale) @ loss)
    return np.sum(parts, axis=0)


def main():
    truth = frozen_targets()
    levels = []
    for level, matrix, weights in aggregates():
        forecasts = np.load(f"quantiles{level}.npy")
        if forecasts.shape != (len(weights), 28, len(Q)):
            raise ValueError(f"Invalid forecast shape at level {level}")
        levels.append(metric(matrix, weights, forecasts, truth))
    scores = np.array(levels)
    print("M5-U by level", scores.mean(1))
    print("M5-U by quantile", scores.mean(0))
    print("M5-U WSPL", scores.mean())
    pd.DataFrame(scores, index=range(1, 13), columns=Q).to_csv("scores.csv", index_label="level")


if __name__ == "__main__":
    main()
