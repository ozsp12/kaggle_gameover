# March Machine Learning Mania: 2025 and 2026

The target is victory of the team with the lower identifier. Brier is the mean squared error between predicted probabilities and binary outcomes. Each edition comprises 63 men's and 63 women's games after the preliminary rounds.

## Local verification

From the project root, use Python 3.12, NumPy, pandas and SciPy:

```sh
python src/march/check.py
```

The verifier reads the [outputs](../../assets/march), repeats combination selection, calculates the 252 round-five predictions (R5) and reproduces scoring and bootstrap. Execution begins with fitted parameters and saved round-four (R4) predictions. Complete retraining of earlier rounds requires additional inputs.

| Edition | R4 Brier | R5 Brier | Official winner | R5 beats public forecast in bootstrap |
|---|---:|---:|---:|---:|
| [2025](https://www.kaggle.com/competitions/march-machine-learning-mania-2025) | 0.117619 | 0.115759 | 0.104115 | 4.13% |
| [2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) | 0.126180 | 0.123998 | 0.109745 | 4.48% |

## Selection and features

Temporal validation used 629 games in 2019 and 2021–2024. The sports stage evaluated 231 configurations per division, recorded in [sport_validation.csv](../../assets/march/sport_validation.csv). The next stage compared 752 men's and 427 women's combinations in [selection.csv](../../assets/march/selection.csv). We selected the lowest Brier among candidates whose log loss did not exceed R4. Validation results are subject to selection bias. We kept the same weights in both editions and the 2024 cutoff for tournament outcomes used during fitting.

- **Men.** The logit combination weights playing-style correction at 70% and strength estimated from odds of reaching the semifinals at 30%. The regional odds for [2025](https://www.sportsbettingdime.com/news/college-basketball/final-four-odds-2025-march-madness-odds-reach-final-four-all-teams/) and [2026](https://www.sportsbettingdime.com/news/college-basketball/final-four-odds-march-madness-2026-odds-reach-final-four-all-teams/) precede the preliminary games. Where no price was available, initial team strength was preserved.
- **Women.** Logit weights are 80% for confidence adjustment based on sports strength and Associated Press polling, and 20% for regularised logistic regression on the game graph.

[model.py](model.py) applies the rules to the parameters in `state.json`. Validation predictions are stored in `validation.csv.gz`. [fit.py](fit.py) contains the fitting functions used by the selected candidates; `fit_women` also requires scikit-learn. Rebuilding features from their sources requires detailed regular-season results through day 132, Kaggle tournament brackets and history, odds and R4 pre-tournament profiles. These inputs and the complete earlier models remain outside this archive.

## Uncertainty and sources

In [games.csv](../../assets/march/games.csv), `core` and `aux` are the two component probabilities. `delta_public` is R5 squared loss minus the winner's public prediction loss for each game. This difference enters only post-selection analysis.

The paired bootstrap samples 63 games with replacement from each division in 200,000 replicates per edition. The 95% percentile interval of the difference R5 minus R4 includes zero in both years. Frequencies reflect reweighting of observed games, with fixed predictions and without generating new brackets.

[Mohammad Odeh's public output](https://www.kaggle.com/code/modeh7/final-solution-ncaa-2025?scriptVersionId=233128800) has six decimal places and produces Brier approximately 1.52 × 10⁻⁸ below the official value. In 2026, [Harrison Horan's forecast](https://github.com/harrisonhoran/kaggle-march-mania-2026-1st-place/tree/c4db013f88cf14a036ed4881bbffb05845f5bcd1) reproduces the official score to numerical precision. In [scores.json](../../assets/march/scores.json), `sha256` identifies the complete pair CSV frozen in the original execution, and `public.sha256_data` identifies the original comparison table. The published subset contains only scored matchups.
