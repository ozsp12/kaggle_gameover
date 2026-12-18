"""Train both models in a fresh directory and keep evaluation separate from selection."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from check import verify_source

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original ATLAS CSV.gz")
    parser.add_argument("--work", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    verify_source(args.data)
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run with Python assertions enabled.")
    work = args.work.resolve()
    work.mkdir(exist_ok=False, parents=True)
    one, two = work / "r1", work / "r2"
    one.mkdir()
    two.mkdir()
    os.environ.update(
        HIGGS_DATA=str(args.data.resolve()), OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="2", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
    )

    def run(folder, script, *arguments):
        print(f"{folder.name} / {script}", *arguments, flush=True)
        subprocess.run([sys.executable, HERE / script, *arguments], cwd=folder, check=True)

    run(one, "train.py")
    run(one, "predict.py")
    for variant in ("0", "1"):
        run(two, "net.py", variant)
    run(two, "crosscheck.py", "0", "1")
    run(two, "select_mix.py", "0", "1")
    run(two, "submit.py")

    # Both prediction files are now sealed. Check each lock before evaluation.
    for folder in (one, two):
        run(folder, "score.py")
    from export import export
    export(work, work / "assets")
    run(work, "check.py", "--assets", work / "assets", "--data", args.data.resolve())


if __name__ == "__main__":
    main()
