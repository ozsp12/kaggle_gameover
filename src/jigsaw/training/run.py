"""Replay round five using the research cache identified by inputs.csv."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

SOURCE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Root of the historical model cache")
    parser.add_argument("output", type=Path, help="New working directory")
    parser.add_argument("--selection-only", action="store_true", help="Use cached R5 features too")
    args = parser.parse_args()
    with (SOURCE / "inputs.csv").open() as f:
        records = list(csv.DictReader(f))
    cache = args.cache.resolve()
    required = [r for r in records if args.selection_only or not r["path"].startswith("r5/")]
    for row in required:
        path = cache / row["path"]
        if not path.is_file() or digest(path) != row["sha256"]:
            raise SystemExit(f"Missing or modified cache file: {path}")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    work = root / "r5/jigsaw"
    work.mkdir(parents=True)
    for key in ("r2", "r3", "r4"):
        (root / key).symlink_to(cache / key, target_is_directory=True)
    for row in required:
        if row["local_name"]:
            (work / row["local_name"]).symlink_to(cache / row["path"])

    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=work, env=env)

    def script(name, *arguments):
        run(sys.executable, "-B", SOURCE / f"{name}.py", *arguments)

    if not args.selection_only:
        script("multi")
        script("phrases")
        script("counter")
        run("g++", "-std=c++17", "-O3", SOURCE / "seg.cpp", "-o", "seg")
        run("./seg")
        script("segment")
        script("segmentmore", "cnn")
        script("segmentmore", "dan")
    script("stack", "--extra", "--tree", "--freeze")
    print("pred.csv SHA-256", digest(work / "pred.csv"))


if __name__ == "__main__":
    main()
