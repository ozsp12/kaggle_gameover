# Santa 2025: Christmas tree packing

In the [Santa 2025 competition](https://www.kaggle.com/competitions/santa-2025/overview/evaluation), each instance contains 1–200 copies of a 15-vertex polygon. Each tree admits translation and rotation. If $L_n$ is the larger of the arrangement's width and height, we minimise $\sum_{n=1}^{200} L_n^2/n$ subject to non-overlap. Since the objective is additive and each instance is independent, we may select the best feasible configuration for each $n$.

Round five started from our round-four coordinates and reduced cost from **69.928493399173 to 69.688322723598**. Improvement exceeded $10^{-12}$ for 168 sizes and $10^{-4}$ for 142. Final cost is 1.3188% above the [winner](https://www.kaggle.com/competitions/santa-2025/leaderboard). The heuristic search does not certify the global optimum.

## Local audit

Run from the root with Python 3.10+, NumPy and Shapely 2. No external data are needed.

```bash
python src/packing/check.py
```

The test decompresses [final.csv.gz](../../assets/packing/final.csv.gz), checks CSV SHA-256, the 20,100 identifiers and coordinate bounds. It then rebuilds polygons at scales 1 and $10^{18}$, uses a spatial index to verify separation and recalculates the score. We apply an internal margin of $10^{-10}$. The smallest observed distance was approximately $8.13\times 10^{-10}$.

- [by_size.csv](../../assets/packing/by_size.csv) records $L_n^2/n$ by stage and the selected candidate. `start` denotes round four.
- [by_stage.csv](../../assets/packing/by_stage.csv) distinguishes each file's isolated score (`score`) from the best total through that stage (`cumulative_score`). Stages reused earlier candidates; gains depend on combination order.
- [report.json](../../assets/packing/report.json) stores counts, differences and hashes. `count`, `material` and `major` use thresholds $10^{-12}$, $10^{-6}$ and $10^{-4}$, respectively.

## Search and refinement

For the second check and new searches, use GNU Make, g++ with C++17, Linux and SciPy. The example creates temporary files outside the repository.

```bash
make -C src/packing
work=$(mktemp -d)
gzip -dc assets/packing/final.csv.gz > "$work/final.csv"
src/packing/exact "$work/final.csv"
python src/packing/check.py --export "$work/start.txt"
src/packing/search seam "$work/seam.txt" 10 "$work/start.txt"
python src/packing/polish.py "$work/next.txt" 10 "$work/start.txt" "$work/seam.txt"
python src/packing/check.py "$work/next.txt"
make -C src/packing clean
```

`exact` checks all 1,333,300 pairs. For intersections and containment, it uses 128-bit integer arithmetic after projecting vertices onto a grid with step $10^{-11}$. Scoring uses vertices before projection.

`search` takes a mode, destination, time budget in seconds and one or more input files with rows `n x y degrees`. Modes `little` and `flank` explore local neighbourhoods. `seam`, `strips` and `warp` transfer strips between sizes. `relay` repositions trees and `extra` mirrors or rotates groups. Repair applies L-BFGS to the collision penalty. `polish.py` solves linear approximations with a trust region and geometric correction (`last`). The `resample` stage reapplied `seam` before `polish.py --quick`.

The example starts from the final solution. The full history of intermediate populations is outside the repository. CPU or wall-clock time, execution order and numerical precision affect new searches. The test reproduces the archived score independently of these choices.
