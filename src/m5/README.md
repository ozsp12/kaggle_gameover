# M5: point and probabilistic forecasts

Training ends on 22 May 2016, after 1,941 days. Evaluation covers the next 28 days, 23 May to 19 June. Prices and the forecast-horizon calendar were available inputs. The 30,490 product-store series form 42,840 series across 12 hierarchical levels.

| Competition | Recorded estimator | Local error | Winner error |
|---|---|---:|---:|
| [Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) | Poisson LightGBM | 0.505859 | 0.520438 |
| [Uncertainty](https://www.kaggle.com/competitions/m5-forecasting-uncertainty) | Calendar residuals and negative binomial | 0.143032 | 0.154200 |

**Accuracy.** The global model uses 94 weekly origins, 42 features and 320 trees. WRMSSE (Weighted Root Mean Squared Scaled Error) averages scaled errors across 12 levels, internally weighted by revenue. The best of the six candidates was `bottomup`. Proportional adjustment to the daily margins from a language model raised the error to 0.533909 (`hybrid`). The original LightGBM already had the favourable score. The comparison covers a single window, and the best variant was identified after scoring.

**Uncertainty.** The means come from `bottomup`. At levels 1–9, the model calibrates logarithmic residuals across 22 historical windows. At the remaining levels, a negative binomial distribution estimates count dispersion. WSPL (Weighted Scaled Pinball Loss) averages losses across 12 levels and nine quantiles, with 10,795,680 predictions.

## Verification and reproduction

Run from the root. The first line uses only the standard library to check [result tables](../../assets/m5), language-model margins and prediction-code hashes. The remaining lines repeat training and evaluation in a new or empty directory with Python 3.12.

```bash
python src/m5/check.py
python -m pip install -r src/m5/requirements.txt
python src/m5/run.py --work ../m5-run
```

The runner preserves the original `m5/` and `comp/m5u/` layout in the working directory. The test data are opened only after saving both forecast families. The 168 language-model estimates are reused from `llm_states.csv` and `llm_categories.csv`. New inference may change these values. `state_context.py` and `category_context.py` generate the training summaries used at this stage. The original Portuguese prompt-context text in `state_context.py` remains unchanged for reproducibility; [state_context_en.py](state_context_en.py) provides an English display version without changing the numerical calculations.

By default, `sources.py` obtains `m5.zip` and `winner.zip` from [Nixtla's M5 archive](https://github.com/Nixtla/m5-forecasts) and `scores.xlsx` from the [organisers](https://github.com/Mcompetitions/M5-methods). Use `--archives DIRECTORY` to supply them locally. `--cross-check` also requires `kaggle.zip` from the [training copy](https://www.kaggle.com/datasets/aryayadav0513/m5-forecasting-accuracy); it compares sources, tests sales perturbations after three cutoffs and recalculates WRMSSE with weights reconstructed in cents. `--prepare-only` stops after data preparation. SHA-256 hashes pin input versions.

`summary.csv` and `levels.csv` include candidates, the statistical baseline `ES_bu` and team `YJ_STU`, identified as YeonJun IN_STU in [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). In `summary.csv`, a negative difference indicates lower error than the team. `direct.csv` measures error of aggregate estimates before reconciliation. `quantiles.csv` details the 108 WSPL terms. `results.json` records the private winner scores, submission IDs and original hashes. Reconstruction allows an absolute metric difference of up to 10⁻⁸ and reports binary-file identity separately.

**Reference.** Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364. [doi:10.1016/j.ijforecast.2021.11.013](https://doi.org/10.1016/j.ijforecast.2021.11.013).
