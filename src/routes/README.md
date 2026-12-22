# Delivery and visiting routes

Round five started from our round-four routes. Each instance has a known, deterministic objective. Selection minimises cost over complete feasible solutions. The searches use heuristic pruning and do not certify global optimality.

| Instance | R4 | R5 | Winner | R5 excess cost |
|---|---:|---:|---:|---:|
| [Prime Paths](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths) | 1,514,747.898384 | 1,514,653.674158 | 1,513,747.360631 | 0.059872% |
| [Stolen Sleigh](https://www.kaggle.com/competitions/santas-stolen-sleigh) | 12,400,811,071.24 | 12,399,628,213.94 | 12,384,507,107.55 | 0.122097% |

The reference scores are from the `PrivateScoreFullPrecision` column of [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle), submissions 9760367 and 2416479, respectively.

## Verification

Run from the root with Python 3.10 or later. The first call checks structure, identifiers and hashes of both final solutions. The second recalculates all 64 costs with the official files [cities.csv](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths/data) and [gifts.csv](https://www.kaggle.com/competitions/santas-stolen-sleigh/data). Either input can be supplied independently.

```bash
python src/routes/check.py
python src/routes/check.py --all --cities data/cities.csv --gifts data/gifts.csv
```

In Prime Paths, the route departs city 0 and returns after visiting 197,769 cities. Every tenth leg incurs a 10% surcharge if the identifier of the departure city is not prime. The audit permits an absolute difference of less than 10⁻⁷.

In Stolen Sleigh, each gift contributes its mass multiplied by the distance travelled until delivery. The 10 kg sleigh also contributes on the return to the North Pole. The audit uses great-circle arcs with radius 6,371 km, decimal arithmetic for the 1,000 kg trip limit and an absolute cost tolerance of 0.001. The final result distributes 100,000 gifts over 1,474 trips.

## Reproducing two stages

```bash
python src/routes/replay.py --cities data/cities.csv --gifts data/gifts.csv --output build/routes
```

The runner restores input candidates and compares each output's SHA-256 with the stage record. `--cities` requires a GCC-compatible C++17 compiler, configurable via `--cxx`. `--gifts` uses only Python's standard library.

- **Prime Paths.** The intermediate `ds2 → n1` pass reorders windows of 55 cities using beam search with width 96 and four branches. `potentials.txt.gz` contains vertex potentials computed with [LKH](http://webhotel4.ruc.dk/~keld/research/LKH-3/), sorted by identifier and multiplied by 10,000. Candidate `n1.csv` precedes the best route, `last`, obtained by alternating-cycle recombination in other searches.
- **Stolen Sleigh.** The final stage connects trips from two solutions when they share gifts. Within each component of this bipartite graph, both sides cover the same gifts. The algorithm switches sides if the gain reaches 0.00001. Combining P with Q and then R produces `sleigh.csv`.

The [outputs](../../assets/routes/) contain the two compressed final CSVs, 44 Prime Paths records and 20 Stolen Sleigh records, including controls. The `*_runs.csv` tables identify variants and hashes of uncompressed CSVs. Compressed JSON files record only successors differing from the final solution and, for the sleigh, the first gift of each trip. Record order includes parallel branches. Reproduction covers the specified stages and reevaluation of every archived candidate. Repeating the complete search history would require the other implementations and temporary states.
