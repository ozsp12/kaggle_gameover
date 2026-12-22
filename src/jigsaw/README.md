# Jigsaw: toxicity classification

The round-five model attained **0.929282** over 97,320 comments in the published private test. The winning team attained **0.947349**. The [competition metric](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/overview/evaluation) combines overall ROC AUC and three power means of order −5, each weighted 25%. The means aggregate nine identity groups and give greater influence to groups with lower AUC.

## Prediction audit

Run from the root with Python 3.11 or later. The first command checks file integrity, selection and arithmetic composition of scores. The second recalculates metrics using the [Kaggle data](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data). Obtain `test_private_expanded.csv` under the competition rules and supply the path to the CSV or ZIP. Both commands use only the standard library.

```bash
python src/jigsaw/check.py
python src/jigsaw/check.py --labels /path/test_private_expanded.csv
```

The [outputs](../../assets/jigsaw) contain 539 candidates in `validation.csv`, IDs and predictions in `pred.csv.gz`, and scores, versions and hashes in `results.json`. The evaluator uses a 0.5 threshold for toxicity and identity, treats missing identities as negatives and awards half credit to ties. The components are overall AUC, subgroup AUC, background-positive/subgroup-negative (BPSN) AUC and background-negative/subgroup-positive (BNSP) AUC.

| Sample | Comments | R5 score |
|---|---:|---:|
| Development, used for selection | 90,299 | 0.929671 |
| Internal holdout | 90,203 | 0.928698 |
| Full test | 97,320 | 0.929282 |
| Test excluding overlaps with 2019 training | 95,652 | 0.928877 |
| Test excluding known overlaps with 2019 and 2018 training | 95,651 | 0.928876 |

In `overlap.csv`, each zero-based index addresses a prediction after the header. The masks record matches by normalised text. The 2018 source was used in the audit of the [round-four MiniLM](https://huggingface.co/navodPeiris/minilm-toxic-classifier/tree/4831179af569756699fdd6132a520dcdbfe07f03). The model preserved the previous prediction on 15 known test overlaps with that source. The complete list of synthetic examples remains unavailable. Only the full test contributes to the scorecard.

## Training and selection

New models were fitted on 1,624,372 comments. A bidirectional multitask recurrent network, a word-pair model, vocabulary interventions and segmented inference were added to the previous models. The combiner generated cross-validated predictions in four development blocks. The selected candidate combined 30% linear models with a smoothed objective, 50% pairwise classifiers and 20% tree-based correction. The development set was consulted repeatedly. Earlier round scores were known.

The [input manifest](training/inputs.csv) identifies intermediate files by SHA-256. Weights, text, labels and historical matrices are outside the repository. **Retraining requires the previous rounds' cache.** With that cache, use Linux, Python 3.12, the versions in `results.json`, and g++ with C++17. `--selection-only` also uses already computed R5 representations.

```bash
python src/jigsaw/training/run.py /path/cache /path/new_run
python src/jigsaw/training/run.py --selection-only /path/cache /path/new_selection
```

Each run creates a new directory. Compare the SHA-256 of `r5/jigsaw/pred.csv` with `sha256.pred.csv` in `results.json`. `freeze_sha256` identifies the original run manifest before script reorganisation. The paired interval in `test.paired` uses influence functions grouped by normalised text, conditional on fixed predictions. Selection and retraining uncertainty are outside that interval.
