# Kaggle Game Over — Technical documentation

[← Back to project overview](../README.md)

This documentation describes the technical execution of ten historical tasks, including forecasting, classification, and mathematical optimization, and distinguishes implementation records from independent evidence of generalization. The experiment used a human-directed conversational agent, which selected methods, implemented code, evaluated candidates, and revised solutions in response to high-level instructions. The investigator directed the scope, stopping decisions, and additional analyses without prescribing the algorithms. The archive contains 36 task-round evaluations over five rounds; the scientific interpretation is given in the [research note](../paper/Kaggle_Game_Over_Article_v16.pdf).

## Technical guides

- [Machine learning and optimization pipeline](ML_PIPELINE.md): stages, inputs, models, evaluation, and retained outputs.
- [Reproduction guide](REPRODUCIBILITY.md): commands, dependencies, and limitations by module.
- [Quality assurance](QUALITY_ASSURANCE.md): automated checks, expected artifacts, and release criteria.

**[Competition, techniques and results guide (PDF, five pages)](Kaggle_Game_Over_Competitions_Techniques_and_Results.pdf)** · [Executive report (PDF, two pages)](Kaggle_Game_Over_Short_Report.pdf) · [Markdown edition](Kaggle_Game_Over_Short_Report.md)

**Round 5 · 17 December 2026**

The reported retrospective comparison produced **three better scores, one tie, and six worse scores**; the exported M5 forecast changes this to two, one, and seven. All six new attempts in the last round improved upon round four. In Prime Paths, the cost was only 0.05987% above the winner's.

[English scorecard (CSV)](../assets/figures/scorecard.csv) · [English scorecard (PNG)](../assets/figures/scorecard.png) · [Original archived graphical report (Portuguese)](../assets/Kaggle_rodada_5.png) · [Archived scorecard](../assets/scoreboard.csv) · [36 evaluations](../assets/attempts.csv) · [Source code](../src/) · [Model outputs](../assets/)

[Project background](../context/README.md) · [Round protocol](../skills/research-workflow/SKILL.md) · [Scientific review brief for Claude](../context/claude_review_brief.md)

## Results

Comparisons use the last recorded attempt per competition, except that M5 Accuracy reports the post-scoring best candidate rather than the exported forecast. R identifies the round that produced the score. Arrows indicate the direction of improvement. Comparisons are made before rounding.

| Competition | Metric | Winner | Project | R | Result |
|---|---|---:|---:|:---:|---|
| [M5 Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) | ↓ WRMSSE | 0.520438 | **0.505859** | 1 | Ahead |
| [M5 Uncertainty](https://www.kaggle.com/competitions/m5-forecasting-uncertainty) | ↓ WSPL | 0.154200 | **0.143032** | 1 | Ahead |
| [Higgs Boson](https://www.kaggle.com/competitions/higgs-boson) | ↑ AMS | 3.805812 | **3.882502** | 2 | Ahead |
| [Santa's Workshop Tour](https://www.kaggle.com/competitions/santa-workshop-tour-2019) | ↓ Total cost | 68,888.043432 | **68,888.043432** | 2 | Tie |
| [Prime Paths](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths) | ↓ Penalized distance | 1,513,747.36 | 1,514,653.67 | 5 | Behind |
| [Santa's Stolen Sleigh](https://www.kaggle.com/competitions/santas-stolen-sleigh) | ↓ WRW | 12,384,507,107.55 | 12,399,628,213.94 | 5 | Behind |
| [Santa 2025](https://www.kaggle.com/competitions/santa-2025) | ↓ ∑ Lₙ²/n | 68.781235 | 69.688323 | 5 | Behind |
| [Jigsaw](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification) | ↑ Bias AUC | 0.947349 | 0.929282 | 5 | Behind |
| [March Mania 2025](https://www.kaggle.com/competitions/march-machine-learning-mania-2025) | ↓ Brier | 0.104115 | 0.115759 | 5 | Behind |
| [March Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) | ↓ Brier | 0.109745 | 0.123998 | 5 | Behind |

Winning team names, submission IDs and values of `PrivateScoreFullPrecision` appear in the [consolidated scorecard](../assets/scoreboard.csv), sourced from [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). The project scores are local measurements, not official Kaggle rankings.

## Reproducing the analysis

Use Python 3.12. From the repository root, the first command checks the three consolidated CSVs against the original report using only the standard library. The subsequent commands install audit dependencies and check the seven modules without downloading competition datasets.

~~~bash
python src/scoreboard.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
~~~

To reconstruct the three archived CSVs, run `python src/scoreboard.py --write`. It reads compressed text fields in the PNG and verifies the SHA-256 of the file and six embedded CSVs. The verifier compares local results with the scorecard, checks the [manifest](../assets/SHA256SUMS) and runs each module in a separate process.

### What each module checks

The first column links to the methods, commands and data sources; the last column points to the evaluated files.

| Module | Checks using repository files | Outputs |
|---|---|---|
| [M5](../src/m5/) | Errors of eight methods and references across 12 levels and losses for nine quantiles. The training runner accepts external files. | [Aggregate forecasts and losses](../assets/m5/) |
| [Higgs](../src/higgs/) | Event classes and significance from aggregated weights. | [R1 and R2 validation and decisions](../assets/higgs/) |
| [Jigsaw](../src/jigsaw/) | Selection among 539 candidates, 97,320 predictions and metric components. | [Predictions and sensitivity](../assets/jigsaw/) |
| [March Mania](../src/march/) | Selection among 1,179 combinations, 252 predictions from fitted parameters, Brier and bootstrap. | [Games, parameters and intervals](../assets/march/) |
| [Workshop](../src/workshop/) | Assignments of 5,000 families and cost from daily totals. | [Two equal-cost allocations](../assets/workshop/) |
| [Prime Paths and Sleigh](../src/routes/) | Integrity, identifiers and route structure of the final solutions. | [44 tours and 20 delivery plans](../assets/routes/) |
| [Santa 2025](../src/packing/) | Geometry, absence of overlap and cost of the 200 configurations. | [Coordinates and stage costs](../assets/packing/) |

Place the following five files in a local `data/` directory and run `python src/verify.py --data data` to recalculate the Higgs and Jigsaw metrics from labels and the Workshop and routing objectives from the complete instances. Each module can also accept its files separately.

- [CERN](https://opendata.cern.ch/record/328): `atlas-higgs-challenge-2014-v2.csv.gz`
- [Jigsaw](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data): `test_private_expanded.csv`
- [Workshop](https://www.kaggle.com/competitions/santa-workshop-tour-2019/data): `family_data.csv`
- [Prime Paths](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths/data): `cities.csv`
- [Stolen Sleigh](https://www.kaggle.com/competitions/santas-stolen-sleigh/data): `gifts.csv`

Full retraining and search have their own requirements. M5 and Higgs include training runners. Jigsaw requires earlier representations and weights. March Mania starts from historical predictions and fitted parameters. Optimization modules preserve final solutions and selected search stages. Additional dependencies, including C++17, are documented in each module.

## Scientific interpretation

**Unit of analysis.** An attempt is the evaluation of a selected solution for a competition and round. Validation tables separately record the candidates evaluated during selection. The [score trajectory](../assets/rounds.csv) separates new attempts from carried-over scores: ten in R1, eight in R2 and six in each subsequent round. For instance, March Mania 2025 reached Brier 0.112258 in R3 and 0.115759 in R5. The scorecard retains R5 despite its higher error.

**Selection and generalization.** The best of six M5 Accuracy candidates was identified on the evaluated window. LightGBM without language-model adjustment attained WRMSSE 0.505859; the full hybrid attained 0.533909. The favorable result cannot be attributed to the language-model adjustment. Using the exported hybrid forecast as the project reference gives an alternative scorecard of **two ahead, one tie and seven behind**. The executive report presents both interpretations. M5 Uncertainty reuses the means of the point forecasts, so the two results are dependent.

The R5 predictions for Jigsaw and March Mania were fixed before calculating the final scores, although earlier round scores were known. Basketball's paired bootstrap resamples the same games for every model with 200,000 replicates per edition. R5 outperformed the winners' public forecasts in 4.13% of the 2025 replicates and 4.48% of 2026. The 95% intervals of the Brier difference between R5 and R4 include zero in both seasons. These frequencies are conditional on the observed games.

**Optimization.** On a fixed instance, successive feasible solutions can be evaluated by the objective itself. The Workshop tie illustrates that distinct allocations may have the same cost. For other searches, the difference from the champion measures the remaining gap to a known reference, not a bound on the global optimum.

## Historical archive and future rounds

Round 5 is an immutable experimental record. The original PNG, machine-readable labels and paths in the historical assets are preserved to maintain checksums, compatibility and reproducibility. The English documentation and scorecard ([CSV](../assets/figures/scorecard.csv), [PNG](../assets/figures/scorecard.png)) are display translations, not altered evaluations.

For future rounds, record the selection rule and inputs before evaluation, identify outputs by SHA-256 and retain regressions in the history. In predictive tasks, keep validation separate from final scoring. For optimization, preserve the complete solution and independent constraint verification.

## References

1. Kaggle. [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). Competition, team and submission tables.
2. Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022). [M5 accuracy competition: Results, findings, and conclusions](https://doi.org/10.1016/j.ijforecast.2021.11.013). *International Journal of Forecasting*, 38(4), 1346–1364.
3. Brier, G. W. (1950). [Verification of forecasts expressed in terms of probability](https://doi.org/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2). *Monthly Weather Review*, 78(1), 1–3.
4. Efron, B. & Tibshirani, R. J. (1993). [An Introduction to the Bootstrap](https://doi.org/10.1201/9780429246593). Chapman & Hall.
