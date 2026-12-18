"""Audit archived M5 tables offline. Optionally compare a fresh run to the archive."""

import argparse
import csv
import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path

SRC = Path(__file__).resolve().parent
ASSETS = SRC.parents[1] / "assets" / "m5"
COUNTS = (1, 3, 10, 3, 7, 9, 21, 30, 70, 3049, 9147, 30490)
QUANTILES = (.005, .025, .165, .25, .5, .75, .835, .975, .995)
METHODS = {"bottomup", "half", "hybrid", "llm_share", "ridge_ipf", "seasonal", "YJ_STU", "ES_bu"}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match(a, b, name, tolerance=2e-12):
    require(math.isclose(a, b, rel_tol=0, abs_tol=tolerance), f"{name}: {a} != {b}")


def metrics(levels_path, summary_path, quantile_path):
    levels = rows(levels_path)
    require(tuple(int(r["count"]) for r in levels) == COUNTS, "Unexpected M5 hierarchy")
    require([int(r["level"]) for r in levels] == list(range(1, 13)), "Incomplete levels")
    summary = rows(summary_path)
    scores = {r["method"]: float(r["WRMSSE"]) for r in summary}
    require(len(summary) == len(METHODS) and set(scores) == METHODS, "Incomplete model list")
    for method, total in scores.items():
        parts = [float(row[method]) for row in levels]
        require(all(math.isfinite(x) and x >= 0 for x in parts), method)
        match(math.fsum(parts) / 12, total, method)
    records = rows(quantile_path)
    require(len(records) == 12, "Missing quantile levels")
    cells = []
    for i, row in enumerate(records, 1):
        # The original pandas export has an unnamed level column.
        require(int(row.pop(next(iter(row)))) == i, "Unexpected level order")
        require(tuple(map(float, row)) == QUANTILES, "Unexpected quantile grid")
        cells.extend(map(float, row.values()))
    require(all(math.isfinite(x) and x >= 0 for x in cells), "Invalid pinball loss")
    return scores, math.fsum(cells) / len(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Compare recomputed scores with stored tables")
    work = parser.parse_args().work
    record = json.loads((ASSETS / "results.json").read_text(encoding="utf-8"))
    accuracy, uncertainty = record["results"]
    scores, wspl = metrics(ASSETS / "levels.csv", ASSETS / "summary.csv", ASSETS / "quantiles.csv")
    match(scores[accuracy["method"]], accuracy["score"], "WRMSSE")
    match(scores["YJ_STU"], accuracy["winner_score"], "YJ_STU export", 1e-10)
    match(wspl, uncertainty["score"], "WSPL")
    for row in rows(ASSETS / "direct.csv"):
        item = rows(ASSETS / "levels.csv")[int(row["level"]) - 1]
        require(item["aggregation"] == row["aggregation"], "Wrong aggregation")
        for method in ("hybrid", "YJ_STU", "bottomup"):
            match(float(row[method]), float(item[method]), method)
    for row in record["results"]:
        reduction = 100 * (1 - row["score"] / row["winner_score"])
        match(reduction, row["reduction_pct"], row["slug"])
    for name in ("llm_categories.csv", "llm_states.csv"):
        series = rows(ASSETS / name)
        expected = [str(date(2016, 5, 23) + timedelta(days=i)) for i in range(28)]
        require([r["date"] for r in series] == expected, name)
    for file, expected in record["sha256"].items():
        if file.endswith((".py", ".csv")) and not file.startswith("m5/results/"):
            path = (SRC if file.endswith(".py") else ASSETS) / Path(file).name
            content = path.read_bytes().replace(b"\r\n", b"\n")
            require(hashlib.sha256(content).hexdigest() == expected, file)
    print(f"M5 | WRMSSE {scores['bottomup']:.12f} | WSPL {wspl:.12f} | 8 methods, 108 cells")
    if work is not None:
        result = work / "m5" / "results"
        replica, quantiles = metrics(result / "levels.csv", result / "summary.csv",
                                     work / "comp" / "m5u" / "scores.csv")
        for name, value in scores.items():
            match(value, replica[name], name, 1e-8)
        match(wspl, quantiles, "Rerun WSPL", 1e-8)
        print("M5 | Recomputed scores agree to absolute tolerance 1e-8")
        outputs = {name: digest for name, digest in record["sha256"].items()
                   if name.startswith("m5/results/") or name.endswith(".npy")}
        differences = [name for name, digest in outputs.items()
                       if hashlib.sha256((work / name).read_bytes()).hexdigest() != digest]
        print(f"M5 | Original hashes matched for {len(outputs) - len(differences)}/{len(outputs)} outputs")
        if differences:
            print("Different byte representation:", ", ".join(differences))


if __name__ == "__main__":
    main()
