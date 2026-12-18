"""Audit the fifth-round Jigsaw snapshot. Only the Python standard library is needed."""
import argparse
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean
from zipfile import is_zipfile, ZipFile

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "jigsaw"
GROUPS = (
    "male", "female", "homosexual_gay_or_lesbian", "christian", "jewish",
    "muslim", "black", "white", "psychiatric_or_mental_illness",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected):
    require(abs(actual - expected) < 1e-12, f"Expected {expected}, got {actual}")


def table(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))


def snapshot():
    result = json.loads((ASSETS / "results.json").read_text(encoding="utf-8"))
    files = {k: (ASSETS / k).read_bytes() for k in ("pred.csv.gz", "validation.csv", "overlap.csv")}
    files["pred.csv"] = gzip.decompress(files["pred.csv.gz"])
    for name, data in files.items():
        require(hashlib.sha256(data).hexdigest() == result["sha256"][name], f"Modified {name}")

    dev = result["selection"]
    scores = list(table(files["validation.csv"]))
    require(len(scores) == len({x["model"] for x in scores}) == dev["N"], "Invalid grid")
    require(all(0 <= float(x["dev_bias_auc"]) <= 1 for x in scores), "Invalid validation value")
    best = max(scores, key=lambda r: float(r["dev_bias_auc"]))
    selected = [x for x in scores if x["selected"] == "1"]
    require(selected == [best] and best["model"] == dev["chosen"], "Inconsistent selection")
    equal(float(best["dev_bias_auc"]), dev["dev"])
    equal(float(next(r for r in scores if r["model"] == "R4")["dev_bias_auc"]), dev["r4"])

    test = result["test"]
    for case in (test, test["sensitivity"]):
        equal(fmean([case["auc"], *case["components"]]), case["score"])
    for phase in ("r4", "chosen"):
        mean, parts = result["internal"][phase]
        equal(mean, fmean(parts))
    pair = test["paired"]
    equal(pair["r5"], test["score"])
    equal(pair["r5"] - pair["r4"], pair["difference"])
    equal(pair["lower"], pair["difference"] - 1.959963984540054 * pair["se"])
    equal(pair["upper"], pair["difference"] + 1.959963984540054 * pair["se"])

    predictions = {}
    for row in table(files["pred.csv"]):
        identifier, pred = int(row["id"]), float(row["prediction"])
        require(identifier not in predictions and 0 <= pred <= 1, "Invalid id or prediction")
        predictions[identifier] = pred
    require(len(predictions) == test["n"] == 97320, "Invalid test size")

    overlap19, overlap18 = set(), set()
    for row in table(files["overlap.csv"]):
        i = int(row["row_index"])
        require(0 <= i < len(predictions) and i not in overlap19 | overlap18, "Invalid exclusion")
        if row["overlap_2019"] == "1":
            overlap19.add(i)
        if row["overlap_2018"] == "1":
            overlap18.add(i)
        require(i in overlap19 or i in overlap18, "Missing exclusion flag")
    require(len(overlap19) == 1668 and len(overlap18) == 15, "Unexpected overlap counts")
    samples = [
        ("full", test, set()),
        ("no_train_duplicates", test["sensitivity"], overlap19),
        ("no_known_duplicates", test["sensitivity_joint"], overlap19 | overlap18),
    ]
    for name, case, excluded in samples:
        require(len(predictions) - len(excluded) == case["n"], f"Invalid size for {name}")
    print(f"Jigsaw R5 | checksums, {len(scores)} models, {len(predictions)} predictions OK")
    return predictions, samples


@contextmanager
def labels_file(path):
    # Some distributions use a .csv suffix for ZIP payloads. Read one member only.
    if is_zipfile(path):
        with ZipFile(path) as archive:
            names = [k for k in archive.namelist() if Path(k).name == "test_private_expanded.csv"]
            require(len(names) == 1, "Expected test_private_expanded.csv inside ZIP")
            with archive.open(names[0]) as f, io.TextIOWrapper(f, encoding="utf-8-sig", newline="") as data:
                yield data
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield f


def indicator(value, missing=False):
    if missing and value.strip().lower() in {"", "nan"}:
        return False
    number = float(value)
    require(0 <= number <= 1, "Invalid ground truth")
    return number >= 0.5


def read_labels(path, predictions):
    labels = {}
    with labels_file(path) as f:
        reader = csv.DictReader(f)
        require({"id", "toxicity", *GROUPS} <= set(reader.fieldnames or ()), "Missing label columns")
        for row in reader:
            identifier = int(row["id"])
            require(identifier in predictions and identifier not in labels, "Unexpected test id")
            labels[identifier] = (indicator(row["toxicity"]), tuple(indicator(row[g], True) for g in GROUPS))
    require(labels.keys() == predictions.keys(), "Incomplete label set")
    return [(p, *labels[k]) for k, p in predictions.items()]


def auc(positive, negative):
    """Midrank Mann–Whitney statistic. Each tied pair contributes one half."""
    require(positive and negative, "AUC needs both classes")
    negatives = sorted(negative)
    wins_twice = sum(bisect_left(negatives, p) + bisect_right(negatives, p) for p in positive)
    return wins_twice / (2 * len(negative) * len(positive))


def bias_auc(rows):
    """Global AUC and the three power means over nine identity groups."""
    overall = auc([p for p, y, _ in rows if y], [p for p, y, _ in rows if not y])
    subgroup, bpsn, bnsp = [], [], []
    for i in range(len(GROUPS)):
        # Cells by identity flag and binary toxicity label, respectively.
        cells = [[[], []], [[], []]]
        for p, y, groups in rows:
            cells[groups[i]][y].append(p)
        (bg_neg, bg_pos), (sub_neg, sub_pos) = cells
        subgroup.append(auc(sub_pos, sub_neg))
        bpsn.append(auc(bg_pos, sub_neg))
        bnsp.append(auc(sub_pos, bg_neg))
    means = [fmean(a ** -5 for a in column) ** -0.2 if min(column) else 0.0
             for column in (subgroup, bpsn, bnsp)]
    return fmean([overall, *means]), overall, means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, help="test_private_expanded.csv or its ZIP archive")
    args = parser.parse_args()
    equal(auc([1, 2], [1, 3]), 0.375)
    predictions, samples = snapshot()
    if args.labels is None:
        print("Integrity only. Supply --labels to recompute the three scores.")
        return
    joined = read_labels(args.labels, predictions)
    for name, case, excluded in samples:
        score, overall, means = bias_auc([r for i, r in enumerate(joined) if i not in excluded])
        equal(score, case["score"])
        if "auc" in case:
            equal(overall, case["auc"])
            for actual, expected in zip(means, case["components"], strict=True):
                equal(actual, expected)
        print(f"{name}: n={case['n']}, Bias AUC={score:.12f} OK")


if __name__ == "__main__":
    main()
