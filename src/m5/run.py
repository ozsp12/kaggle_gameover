"""Recreate both M5 experiments in a separate directory, preserving original file hashes."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

SRC = Path(__file__).resolve().parent
ASSETS = SRC.parents[1] / "assets" / "m5"
SCRIPTS = (
    "bottomup.py", "forecast.py", "score.py", "category_context.py", "state_context.py",
    "prepare.py", "sources.py", "causality_check.py",
)


def prepare(work, archives, cross_check):
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise ValueError(f"Use an empty directory for --work: {work}")
    # These original scripts and manifests refer to the following relative paths.
    accuracy = work / "m5"
    uncertainty = work / "comp" / "m5u"
    src = accuracy / "src"
    data = accuracy / "data"
    for path in (src, data, uncertainty):
        path.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        shutil.copyfile(SRC / name, src / name)
    for name in ("llm_categories.csv", "llm_states.csv"):
        shutil.copyfile(ASSETS / name, src / name)
    shutil.copyfile(SRC / "independent.py", src / "check.py")
    for name in ("fit.py", "eval_m5u.py"):
        shutil.copyfile(SRC / name, uncertainty / name)
    if archives is not None:
        required = ["m5.zip", "scores.xlsx", "winner.zip"]
        if cross_check:
            required.append("kaggle.zip")
        for name in required:
            shutil.copyfile(archives / name, data / name)
    return accuracy, uncertainty


def run(directory, *args):
    print("+", directory.name, *args, flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)  # The original pipeline uses assertions as safeguards.
    subprocess.run([sys.executable, *args], cwd=directory, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="New or empty experiment directory")
    parser.add_argument("--archives", type=Path, help="Read input archives locally instead of downloading")
    parser.add_argument("--cross-check", action="store_true", help="Check Kaggle copy and revenue weights")
    parser.add_argument("--prepare-only", action="store_true", help="Stop after validating data sources")
    args = parser.parse_args()
    work = args.work.resolve()
    run(SRC, "check.py")
    accuracy, uncertainty = prepare(work, args.archives, args.cross_check)
    run(accuracy, "src/sources.py", *([] if args.cross_check else ["--skip-kaggle"]))
    if args.prepare_only:
        return
    if args.cross_check:
        run(accuracy, "src/causality_check.py")
    run(accuracy, "src/bottomup.py")
    run(accuracy, "src/forecast.py")
    run(uncertainty, "fit.py")
    # Both forecast sets have now been sealed. Only the evaluators open the targets.
    run(accuracy, "src/score.py")
    run(uncertainty, "eval_m5u.py")
    if args.cross_check:
        run(accuracy, "src/check.py")
    run(SRC, "check.py", "--work", str(work))


if __name__ == "__main__":
    main()
