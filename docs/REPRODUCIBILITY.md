# Reproduction guide

[Pipeline](ML_PIPELINE.md) · [Quality assurance](QUALITY_ASSURANCE.md)

Run from the repository root with Python 3.12. Reproduction has three different scopes: validating an archived artifact, recomputing a metric from the underlying released labels or instance, and retraining or rerunning a model/search from its original inputs. These scopes are not interchangeable. The repository supports the first for all seven modules; the other scopes require additional inputs and, in several cases, unpublished intermediate states.

## 1. Offline archive audit

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/run_qa.py --full
~~~

The full local audit runs the new consistency tests and the original independent module checkers. No competition data download or training is initiated. The historic report and manifest are preserved exactly, even where filenames or internal labels are in Portuguese. The English display scorecard lives under [assets/figures](../assets/figures/).

## 2. Recompute metrics using original data

Obtain data in accordance with each source's rules and place the following files in an ignored local `data/` directory. Downloading them is not part of the offline audit.

| File | Source |
|---|---|
| `atlas-higgs-challenge-2014-v2.csv.gz` | [CERN Open Data record 328](https://opendata.cern.ch/record/328) |
| `test_private_expanded.csv` | [Jigsaw data](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data) |
| `family_data.csv` | [Workshop data](https://www.kaggle.com/competitions/santa-workshop-tour-2019/data) |
| `cities.csv` | [Prime Paths data](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths/data) |
| `gifts.csv` | [Stolen Sleigh data](https://www.kaggle.com/competitions/santas-stolen-sleigh/data) |

~~~bash
python src/verify.py --data data
~~~

This mode requires all five files; individual checkers support smaller scopes, documented in their module READMEs. It does not rerun training or recreate all original outputs.

## 3. Replay or retrain

| Module | Command or entry point | Scope and requirements |
|---|---|---|
| [M5](../src/m5/README.md) | `python src/m5/run.py --work build/m5 --archives data/m5` | Install module requirements. Supply m5.zip, winner.zip and scores.xlsx; --cross-check additionally needs kaggle.zip. Replays saved language-model aggregate estimates, not a fresh LLM session. |
| [Higgs](../src/higgs/README.md) | `python src/higgs/run.py --data data/atlas-higgs-challenge-2014-v2.csv.gz --work build/higgs` | Install module requirements; CPU retraining and export. Floating-point and library differences can affect predictions. |
| [Jigsaw](../src/jigsaw/README.md) | `python src/jigsaw/training/run.py LOCAL_CACHE build/jigsaw` | Requires the unpublished historical cache, versions listed in the module, and C++17. Selection-only also needs saved R5 features. Not fully reproducible from the public checkout. |
| [March](../src/march/README.md) | `python src/march/check.py` | Replays inference from fitted state and recomputes Brier and bootstrap. Full fitting requires historical inputs not included in the archive. |
| [Workshop](../src/workshop/README.md) | `python src/workshop/solve.py data/family_data.csv build/workshop.csv` | Replays restricted integer search from archived patterns; does not recreate original column generation. |
| [Routes](../src/routes/README.md) | `python src/routes/replay.py --cities data/cities.csv --gifts data/gifts.csv --output build/routes` | Original instances and C++17 compiler are required for the specified stages; partial search replay. |
| [Packing](../src/packing/README.md) | `python src/packing/check.py` | Checks geometry and cost from archived coordinates; the module README provides build/search commands to explore further from the final solution. |

Create `build/` as needed and use new or empty working directories. If a command fails because a required dataset, model cache, or compiler is unavailable, record that limitation rather than silently substituting an input. Archive results and new run outputs must never be conflated with the original training execution. For a fresh run, report actual environment versions, input and output hashes, command status, resource usage and any numeric tolerance.
