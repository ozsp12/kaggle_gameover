"""Replay the restricted Workshop search on the support of the priced columns."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from check import ASSETS, read_data, read_solution, cost, evaluate


def optimize(data, cutoff, radius, seconds):
    initial = read_solution(ASSETS / "seed.csv")
    choices = [{initial[i]} for i in range(5000)]
    with (ASSETS / 'patterns.csv').open() as fp:
        for row in csv.DictReader(fp):
            if float(row["lp_weight"]) > cutoff:
                for i in map(int, row["flexible_ids"].split()):
                    choices[i].add(int(row["day"]))

    prices, integer, entries, rhs = [], [], [], []

    def var(c, binary=True):
        prices.append(float(c))
        integer.append(int(binary))
        return len(prices) - 1

    def equal(terms, value):
        entries.extend((len(rhs), v, c) for v, c in terms)
        rhs.append(value)

    base = np.zeros(101, dtype=int)
    seed_load = base.copy()
    assignments = {}
    incidence = defaultdict(list)
    for i, options in enumerate(choices):
        size = data[i][-1]
        seed_load[initial[i]] += size
        if len(options) == 1:
            base[initial[i]] += size
            continue
        assignments[i] = {d: var(cost(data[i], d)[0]) for d in sorted(options)}
        equal([(v, 1) for v in assignments[i].values()], 1)
        for d, v in assignments[i].items():
            incidence[d].append((v, -size))

    # Each day picks a single attainable occupancy within the search radius.
    states = {}
    for d in range(1, 101):
        reachable = {int(base[d])}
        for _, neg in incidence[d]:
            reachable |= {k - neg for k in reachable if k - neg <= 300}
        states[d] = {k: var(0) for k in sorted(reachable)
                     if 125 <= k <= 300 and abs(k - seed_load[d]) <= radius}
        equal([(v, 1) for v in states[d].values()], 1)
        equal(incidence[d] + [(v, k) for k, v in states[d].items()], base[d])

    # Adjacent state marginals imply a single nonzero edge. Continuous flows suffice.
    for d in range(1, 100):
        left, right = states[d], states[d + 1]
        edges = {(u, v): var((u - 125) / 400 * u ** (0.5 + abs(u-v)/50), False)
                 for u in left for v in right}
        for u in left:
            equal([(edges[u, v], 1) for v in right] + [(left[u], -1)], 0)
        for v in right:
            equal([(edges[u, v], 1) for u in left] + [(right[v], -1)], 0)
    for u, v in states[100].items():
        prices[v] += (u - 125) / 400 * u ** .5

    rows, cols, weights = zip(*entries)
    mat = coo_matrix((weights, (rows, cols)), shape=(len(rhs), len(prices))).tocsc()
    out = milp(prices, integrality=integer, bounds=Bounds(0, 1),
               constraints=LinearConstraint(mat, rhs, rhs),
               options={"mip_rel_gap": 1e-10, "time_limit": seconds})
    if out.x is None:
        raise RuntimeError(out.message)
    answer = dict(initial)
    for i, alternatives in assignments.items():
        day, = [d for d, v in alternatives.items() if out.x[v] > .5]
        answer[i] = day
    print(len(assignments), "flexible families.", out.message)
    return answer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family_data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cutoff", type=float, default=1e-8)
    p.add_argument("--radius", type=int, default=5)
    p.add_argument("--seconds", type=float, default=90)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output file.")
    data = read_data(args.family_data)
    answer = optimize(data, args.cutoff, args.radius, args.seconds)
    print("Full cost", evaluate(data, answer)[0])
    with args.output.open("x", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["family_id", "assigned_day"])
        w.writerows(sorted(answer.items()))


if __name__ == "__main__":
    main()
