"""Sequential LP and nonlinear geometric repair, adapted from R5 last and quick."""

import argparse
import ctypes as ct
import math
from pathlib import Path
import time
import warnings

import numpy as np
import scipy.optimize as opt
from scipy.sparse import coo_matrix

from check import SIZES, groups, load, require, score, vertices


class Linearization:
    """Bound the sparse assembly and share storage with the local C++ library."""

    def __init__(self):
        self.lib = ct.CDLL(str(Path(__file__).resolve().with_name("tangent.so")))
        vec = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
        index = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
        integer, real = ct.c_int, ct.c_double
        self.lib.build.argtypes = [
            integer, vec, vec, real, real, index, index, vec, vec, integer, real, integer,
        ]
        self.lib.build.restype = integer
        self.lib.fix.argtypes = [integer, vec, real, integer, integer]
        self.lib.fix.restype = real
        self.rows = np.empty(240000, np.int32)
        self.cols = np.empty_like(self.rows)
        self.values = np.empty(len(self.rows))
        self.rhs = np.empty_like(self.values)

    def solve(self, x, n, radius, relax, prediction=None):
        use_prediction = int(prediction is not None)
        nnz = self.lib.build(
            n, x, x if prediction is None else prediction, 1.8e-9, radius,
            self.rows, self.cols, self.values, self.rhs, use_prediction, relax, len(self.rows),
        )
        if nnz < 0:
            raise ValueError("Linearization exceeds the allocated sparse matrix")
        constraints = self.rows[nnz]
        if constraints <= 0:
            return None
        a = coo_matrix(
            (self.values[:nnz], (self.rows[:nnz], self.cols[:nnz])),
            shape=(constraints, 3*n + 1),
        ).tocsr()
        objective = np.zeros_like(x)
        objective[-1] = 1
        bounds = np.full_like(x, radius)
        bounds[2:-1:3] *= 2.3
        bounds[-1] *= 3.
        options = dict(threads=1, primal_feasibility_tolerance=1e-9,
                       dual_feasibility_tolerance=1e-9)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options.*threads",
                                    category=opt.OptimizeWarning)
            solution = opt.linprog(
                objective, a, self.rhs[:constraints], bounds=np.stack((-bounds, bounds), 1),
                method="highs-ds", options=options,
            )
        return x + solution.x if solution.success else None

    def step(self, x, n, radius, relax):
        def admissible(candidate):
            side = self.lib.fix(n, candidate, 1.5e-9, 440, int(radius > .012))
            return side < x[-1] - 1e-9

        y = self.solve(x, n, radius, relax)
        if y is None or y[-1] >= x[-1] - 1e-9:
            return None
        z = self.solve(x, n, radius, 0., y)
        if z is not None and z[-1] < x[-1] - 1e-8 and admissible(z):
            return z
        if radius > .002 and relax > 0 and admissible(y):
            return y
        return None


def pack(row):
    x, y, deg = row.T
    t = np.radians(deg)
    entries = np.stack((x - .3*np.sin(t), y + .3*np.cos(t), t), axis=1)
    side = np.ptp(vertices(row).reshape(-1, 2), axis=0).max()
    return np.append(entries.ravel(), side)


def unpack(x):
    a, b, t = x[:-1].reshape(-1, 3).T
    return np.stack((np.full(len(t), len(t)), a + .3*np.sin(t),
                     b - .3*np.cos(t), np.degrees(t)), axis=1)


def refine(inputs, quick, seconds):
    solver = Linearization()
    rng = np.random.default_rng(3038452 if quick else 991289)
    packs = []
    for path in inputs:
        data = load(path)
        score(data, 1.)
        packs.append({n: pack(row) for n, row in groups(data)})
    best = {n: min((p[n] for p in packs), key=lambda x: x[-1]) for n in SIZES}
    first = [.008, .002, .00013] if quick else [.015, .006, .001, .00015, .000006]
    later = [[.02, .005, .0003], [.023, .009, .002, .00033], [.008, .004, .0004]]
    deadline = time.monotonic() + seconds
    for iteration in range(20):
        order = list(range(2, 201))
        rng.shuffle(order)
        if iteration == 0:
            order.sort(key=lambda n: best[n][-1] >= packs[0][n][-1] - 1e-8)
        for n in order:
            for radius in first if iteration == 0 else later[iteration % 3]:
                if time.monotonic() >= deadline:
                    return best
                relax = 0.
                if radius > .002:
                    relax = rng.uniform(.4, 2.7) if iteration else (.9 if quick else 2.2)
                candidate = solver.step(best[n], n, radius, relax)
                if candidate is not None:
                    best[n] = candidate
                elif radius < .0008:
                    break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("seconds", type=int)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    require(args.seconds > 0, "Use a positive time budget")
    require(not args.output.exists(), "Choose a new output file")
    chosen = refine(args.inputs, args.quick, args.seconds)
    data = np.vstack([unpack(chosen[n]) for n in SIZES])
    terms, _ = score(data, 1.)
    with args.output.open("x") as output:
        np.savetxt(output, data, fmt=["%d", "%.17g", "%.17g", "%.17g"])
    print(f"Refined score = {math.fsum(terms):.12f}")


if __name__ == "__main__":
    main()
