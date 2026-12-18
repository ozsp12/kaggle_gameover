"""Rerun the Prime n1 beam search or Sleigh's final component exchanges."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

from check import (
    archived, encode_prime, encode_sleigh, gift_data, metadata, require, restore, trip_cost
)


def beam(cities, output, compiler):
    """Replay ds2 -> n1. This candidate belongs to an intermediate branch."""
    meta = metadata("prime")
    _, tour = next(restore("prime", ["ds2"]))
    initial = encode_prime(tour)
    require(sha256(initial).hexdigest() == meta["ds2"]["sha256"], "Bad ds2 input")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        binary = tmp / "beam"
        seed = tmp / "ds2.csv"
        potentials = tmp / "potentials.txt"
        seed.write_bytes(initial)
        potentials.write_bytes(archived("potentials.txt.gz"))
        src = Path(__file__).resolve().with_name("beam.cpp")
        subprocess.run([compiler, "-O3", "-std=c++17", src, "-o", binary], check=True)
        subprocess.run([binary, cities, seed, potentials, tmp / "n1.csv"], check=True)
        raw = (tmp / "n1.csv").read_bytes()
    require(sha256(raw).hexdigest() == meta["n1"]["sha256"], "Beam result differs from n1")
    output.write_bytes(raw)
    print(f"prime | ds2 -> n1 | {meta['n1']['score']} | SHA-256 OK")


def stitch(left, right, points):
    """Two trips on opposite sides are connected if they share a gift.

    Every component covers exactly the same gifts on each side, so choosing
    a side per component preserves both coverage and trip capacities.
    """
    n = len(left)
    parent = list(range(n + len(right)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    left_trip = {gift: i for i, trip in enumerate(left) for gift in trip}
    for j, trip in enumerate(right, n):
        for i in sorted({left_trip[g] for g in trip}):
            parent[find(j)] = find(i)
    delta = [0.] * len(parent)
    for i, trip in enumerate(left):
        delta[find(i)] += trip_cost(trip, points)[0]
    for j, trip in enumerate(right, n):
        delta[find(j)] -= trip_cost(trip, points)[0]
    # Preserve the left side whenever the gain is below the R5 threshold.
    result = [trip for i, trip in enumerate(left) if delta[find(i)] < 1e-5]
    result.extend(trip for j, trip in enumerate(right, n) if delta[find(j)] >= 1e-5)
    return result


def mix(gifts, output):
    points = gift_data(gifts)
    meta = metadata("sleigh")
    parents = dict(restore("sleigh", ["p", "q", "r"]))
    for stage, trips in parents.items():
        digest = sha256(encode_sleigh(trips)).hexdigest()
        require(digest == meta[stage]["sha256"], f"Bad {stage} input")
    current = parents["p"]
    for stage in ("q", "r"):
        current = stitch(current, parents[stage], points)
    raw = encode_sleigh(current)
    require(sha256(raw).hexdigest() == meta["final"]["sha256"], "Sleigh mismatch")
    output.write_bytes(raw)
    print(f"sleigh | p + q + r -> final | {meta['final']['score']} | SHA-256 OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=Path)
    parser.add_argument("--gifts", type=Path)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.cities or args.gifts):
        parser.error("Provide at least one of --cities or --gifts")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.cities:
        beam(args.cities, args.output / "n1.csv", args.cxx)
    if args.gifts:
        mix(args.gifts, args.output / "sleigh.csv")


if __name__ == "__main__":
    main()
