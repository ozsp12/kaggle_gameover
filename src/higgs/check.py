"""Validate the compact Higgs predictions and optionally re-score with CERN data."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "higgs"
CERN_SHA256 = "f370a6c17b2c8f552fb4620385cf8667f9943a5b1afb3f7c6ead84510d04a8dc"
ROUNDS = ("r1", "r2")
CANDIDATES = range(350_000, 900_000)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ams(signal, background):
    regularized = background + 10.0
    return math.sqrt(
        2.0 * ((signal + regularized) * math.log1p(signal / regularized) - signal)
    )


def verify_source(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == CERN_SHA256,
            "Expected atlas-higgs-challenge-2014-v2.csv.gz, CERN record 328")


def selected_events(assets, report):
    path = assets / "predictions.csv.gz"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == report["predictions_sha256"],
            "The predictions archive has changed")
    selected = {r: set() for r in ROUNDS}
    last_id = CANDIDATES.start - 1
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        rows = csv.reader(stream)
        require(next(rows) == ["EventId", *ROUNDS], "Unexpected predictions schema")
        for event, r1, r2 in rows:
            event = int(event)
            require(event in CANDIDATES and event > last_id, "Invalid or repeated EventId")
            require((r1, r2) in {("0", "1"), ("1", "0"), ("1", "1")}, "Invalid classes")
            for key, label in zip(ROUNDS, (r1, r2)):
                if label == "1":
                    selected[key].add(event)
            last_id = event
    return selected


def rescore(path, selected, report):
    """CERN labels and weights are opened only for this optional cross-check."""
    verify_source(path)
    weights = {r: {"s": [], "b": []} for r in ROUNDS}
    seen = set()
    n = 0
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        event_id, split, truth, weight = (
            header.index(name) for name in ("EventId", "KaggleSet", "Label", "KaggleWeight")
        )
        for row in rows:
            if row[split] not in ("b", "v"):
                continue
            event = int(row[event_id])
            require(event in CANDIDATES and event not in seen, "Unexpected CERN event")
            seen.add(event)
            if row[split] == "v":
                n += 1
                for key in ROUNDS:
                    if event in selected[key]:
                        weights[key][row[truth]].append(float(row[weight]))
    require(n == 450_000 and len(seen) == len(CANDIDATES), "CERN split mismatch")
    for key in ROUNDS:
        result = report[key]
        signal, background = (weights[key][cl] for cl in ("s", "b"))
        require(len(signal) + len(background) == result["selected"], "Private count mismatch")
        for values, field in ((signal, "s"), (background, "b")):
            require(abs(math.fsum(values) - result[field]) < 1e-8, f"{key}: {field} mismatch")
        score = ams(math.fsum(signal), math.fsum(background))
        require(abs(score - result["private_score"]) < 1e-10, f"{key}: AMS mismatch")
        print(f"CERN {key}: {score:.12f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Optional CERN gzip for event-level scoring")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    args = parser.parse_args()
    report = json.loads((args.assets / "scores.json").read_text(encoding="utf-8"))
    spec = json.loads((args.assets / "spec.json").read_text(encoding="utf-8"))
    selected = selected_events(args.assets, report)
    with (args.assets / "validation.csv").open(encoding="utf-8") as f:
        models = list(csv.DictReader(f))
    require(len(models) == 6, "Missing model metrics")
    final = models[-1]
    for key, field in (("auc", "auc"), ("logloss", "cv_logloss"), ("ams", "cv_raw")):
        require(abs(float(final[key]) - spec[field]) < 1e-10, "Invalid validation summary")
    for key in ROUNDS:
        result = report[key]
        require(len(selected[key]) == round(len(CANDIDATES) * result["fraction"]),
                f"{key}: threshold mismatch")
        value = ams(result["s"], result["b"])
        require(abs(result["private_score"] - value) < 1e-10, f"{key}: inconsistent AMS")
        require(abs(result["second_check"] - value) < 1e-10, f"{key}: scalar check failed")
        print(f"Higgs {key}: {value:.12f}, {len(selected[key])} selected out of {len(CANDIDATES)}")
    if args.data:
        rescore(args.data, selected, report)


if __name__ == "__main__":
    main()
