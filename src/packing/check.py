"""Validate R5 from the published coordinates or score a fresh search snapshot."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import shapely as shp

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "packing"
SIZES = range(1, 201)
TREE = np.array([
    [0, .8], [.125, .5], [.0625, .5], [.2, .25], [.1, .25],
    [.35, 0], [.075, 0], [.075, -.2], [-.075, -.2], [-.075, 0],
    [-.35, 0], [-.1, .25], [-.2, .25], [-.0625, .5], [-.125, .5],
])
EXPECTED = np.repeat(list(SIZES), list(SIZES))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_csv(raw):
    table = csv.reader(io.StringIO(raw.decode("ascii")))
    require(next(table) == ["id", "x", "y", "deg"], "Invalid header")
    output = []
    for n in SIZES:
        for j in range(n):
            row = next(table, [])
            key = f"{n:03d}_{j}"
            require(len(row) == 4 and row[0] == key, f"Expected {key}")
            require(all(x.startswith("s") for x in row[1:]), f"Missing prefix at {key}")
            output.append([n, *(float(x[1:]) for x in row[1:])])
    require(next(table, None) is None, "Unexpected extra row")
    return np.array(output)


def load(path):
    if path.suffix == ".txt":
        return np.loadtxt(path)
    raw = path.read_bytes()
    return load_csv(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def groups(data):
    require(data.shape == (20100, 4), "Expected 20,100 placements")
    require(np.array_equal(data[:, 0], EXPECTED), "Rows must be ordered by size")
    require(np.isfinite(data).all() and np.max(np.abs(data[:, 1:3])) <= 100,
            "Nonfinite data or coordinates outside [-100, 100]")
    for n in SIZES:
        start = n * (n - 1) // 2
        yield n, data[start:start+n, 1:]


def vertices(row):
    x, y, deg = row.T
    angle = deg * np.pi / 180
    co, si = np.cos(angle)[:, None], np.sin(angle)[:, None]
    a, b = TREE.T
    return np.stack((a*co - b*si + x[:, None], a*si + b*co + y[:, None]), axis=2)


def score(data, scale):
    terms, clearance = [], math.inf
    for n, row in groups(data):
        polygons = shp.polygons(vertices(row) * scale)
        require(shp.is_valid(polygons).all(), f"Invalid polygon at n={n}")
        a, b = shp.STRtree(polygons).query(polygons)
        i, j = a[a < b], b[a < b]
        if len(i):
            # Our search uses a positive safety margin, stricter than permitting contact.
            distance = float(shp.distance(polygons[i], polygons[j]).min() / scale)
            require(distance > 1e-10, f"Insufficient separation at n={n}")
            clearance = min(clearance, distance)
        x, y, X, Y = shp.total_bounds(polygons)
        terms.append(float((max(X-x, Y-y) / scale)**2 / n))
    return np.array(terms), clearance


def close(a, b, tolerance=1e-10):
    require(np.allclose(a, b, rtol=0, atol=tolerance), f"Mismatch: {a} vs {b}")


def audit(terms, clearance):
    doc = json.loads((ASSETS / "report.json").read_text())
    payload = gzip.decompress((ASSETS / "final.csv.gz").read_bytes())
    require(hashlib.sha256(payload).hexdigest() == doc["sha"], "Unexpected CSV digest")
    with (ASSETS / "by_size.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (ASSETS / "by_stage.csv").open() as f:
        stages = list(csv.DictReader(f))
    require([int(r["n"]) for r in rows] == list(SIZES), "Incomplete size table")
    best = np.full(200, np.inf)
    for stage in stages:
        values = np.array([float(row[stage["stage"]]) for row in rows])
        selected = np.minimum(best, values)
        close(math.fsum(values), float(stage["score"]))
        close(math.fsum(selected), float(stage["cumulative_score"]))
        if stage["gain"]:
            close(math.fsum(best - selected), float(stage["gain"]))
            require(sum(best - selected > 1e-12) == int(stage["improved_groups_gt_1e-12"]),
                    f"Bad improvement count at {stage['stage']}")
        best = selected
    close(best, terms, 1e-12)
    close([float(row[row["selected"]]) for row in rows], terms, 1e-12)
    close([float(row["round_5"]) for row in rows], terms, 1e-12)
    before = np.array([float(row["start"]) for row in rows])
    close(math.fsum(before), doc["initial"])
    close(math.fsum(terms), doc["final"])
    close(doc["final"] - doc["winner"], doc["gap"])
    close(doc["initial"] - doc["final"], doc["gain"])
    close(clearance, doc["clear"], 1e-12)
    require(min(before - terms) >= -1e-12, "A size regressed")
    for key, tol in [("count", 1e-12), ("material", 1e-6), ("major", 1e-4)]:
        require(sum(before - terms > tol) == doc[key], f"Bad {key} count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="CSV, CSV.gz or search TXT")
    parser.add_argument("--export", type=Path, help="Save solver input, without overwriting")
    args = parser.parse_args()
    data = load(args.input or ASSETS / "final.csv.gz")
    terms, distance = score(data, 1.)
    scaled, scaled_distance = score(data, 1e18)
    close(terms, scaled, 1e-12)
    if args.input is None:
        audit(terms, min(distance, scaled_distance))
    if args.export:
        with args.export.open("x") as stream:
            np.savetxt(stream, data, fmt=["%d", "%.17g", "%.17g", "%.17g"])
    print(f"Santa 2025 OK | n=1..200 | 20,100 placements | score={math.fsum(terms):.12f}")


if __name__ == "__main__":
    main()
