"""Generate compact artifacts from a finished run. No event labels are exported."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from check import CANDIDATES, ROUNDS, require
from features import ams, training


def validation(work, spec, frac_r1):
    frame = training()
    y = (frame.Label == "s").to_numpy(dtype=float)
    w = frame.KaggleWeight.to_numpy()
    scaled = w / np.where(y, w[y > 0].mean(), w[y == 0].mean())
    r1 = np.load(work / "r1" / "oof.npy")
    v0, v1 = (np.load(work / "r2" / f"v{i}_oof.npy") @ spec["epochs"] for i in (0, 1))
    combined = np.column_stack([np.ones(len(y)), r1[:, 0], v0, v1]) @ spec["logit_coeff"]
    for name, logits, frac in [
        ("lightgbm", r1[:, 0], frac_r1),
        ("mlp", r1[:, 1], frac_r1),
        ("blend_r1", r1 @ [0.55, 0.45], frac_r1),
        ("multi_v0", v0, spec["frac"]),
        ("binary_v1", v1, spec["frac"]),
        ("blend_r2", combined, spec["frac"]),
    ]:
        indices = np.argsort(-logits)[:round(frac * len(y))]
        s = (w * y)[indices].sum()
        b = (w * (1.0 - y))[indices].sum()
        roc = roc_auc_score(y, logits, sample_weight=w)
        loss = np.average(np.logaddexp(0, logits) - y * logits, weights=scaled)
        yield name, frac, roc, loss, ams(s, b)


def export(work, output):
    output.mkdir(parents=True, exist_ok=False)
    spec = json.loads((work / "r2" / "spec.json").read_text())
    frac_r1 = float((work / "r1" / "threshold.txt").read_text())
    (output / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    with (output / "validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "fraction", "auc", "logloss", "ams"])
        writer.writerows(validation(work, spec, frac_r1))

    report = {}
    bits = pd.DataFrame({"EventId": CANDIDATES})
    for key, frac in zip(ROUNDS, [frac_r1, spec["frac"]]):
        source = work / key
        result = json.loads((source / "result.json").read_text(encoding="utf-8"))
        path = source / "submission.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == result["submission_sha256"] == (source / "lock.txt").read_text(),
                "The submitted CSV no longer matches its recorded digest")
        predicted = pd.read_csv(path)
        require(bits.EventId.equals(predicted.EventId), "Events are not in canonical order")
        bits[key] = predicted.Class.eq("s").astype("int8")
        report[key] = {k: result[k] for k in (
            "private_score", "second_check", "selected", "s", "b", "private_n",
            "training_n", "submission_sha256"
        )}
        report[key]["fraction"] = frac

    raw = bits[(bits.r1 + bits.r2) > 0].to_csv(index=False, lineterminator="\n").encode("ascii")
    archive = output / "predictions.csv.gz"
    with archive.open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as target:
            target.write(raw)
    report.update(
        predictions_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        competition="https://www.kaggle.com/competitions/higgs-boson",
        source="https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8",
        metric="AMS", b_reg=10, winner="Gábor Melis", winner_score=3.805812461763439,
        winner_submission_id=963526,
    )
    (output / "scores.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
