# Kaggle Game Over

## Can an AI agent beat Kaggle's competition winners?

> **The challenge (prompt, paraphrased):** "Find ten major Kaggle challenges, try to beat their winners and show me the results."

I work with machine learning, but for this experiment I deliberately used simple prompts, as if I were a novice. I let ChatGPT choose the algorithms, write the code, run the models and improve its solutions. The selected challenges span forecasting, classification and mathematical optimisation.

**10 challenges · 5 rounds · 36 evaluations**

## The results

**3 ahead of the historical winner · 1 tie · 6 behind**

![Kaggle Game Over: relative margins against historical winning scores for all ten competitions](docs/scorecard.png)

| Competition | Problem | Metric | Winning score | AI agent | Margin |
|---|---|---|---:|---:|---:|
| [M5 Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) | Sales forecasting | WRMSSE ↓ | 0.520438 | 0.505859 | **+2.80%** |
| [M5 Uncertainty](https://www.kaggle.com/c/m5-forecasting-uncertainty) | Demand uncertainty | WSPL ↓ | 0.154200 | 0.143032 | **+7.24%** |
| [Higgs Boson](https://www.kaggle.com/c/higgs-boson) | Particle classification | AMS ↑ | 3.805812 | 3.882502 | **+2.02%** |
| [Jigsaw](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) | Toxicity and fairness | Bias AUC ↑ | 0.947349 | 0.929282 | -1.91% |
| [March Mania 2025](https://www.kaggle.com/c/march-machine-learning-mania-2025) | Basketball predictions | Brier ↓ | 0.104115 | 0.115759 | -11.18% |
| [March Mania 2026](https://www.kaggle.com/c/march-machine-learning-mania-2026) | Basketball predictions | Brier ↓ | 0.109745 | 0.123998 | -12.99% |
| [Stolen Sleigh](https://www.kaggle.com/c/santas-stolen-sleigh) | Delivery routing | WRW / 10⁹ ↓ | 12.384507 | 12.399628 | -0.12% |
| [Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths) | Travelling salesman | Distance / 10⁶ ↓ | 1.513747 | 1.514654 | -0.06% |
| [Workshop Tour](https://www.kaggle.com/c/santa-workshop-tour-2019) | Family scheduling | Total cost ↓ | 68,888.043 | 68,888.043 | **0.00%** |
| [Santa 2025](https://www.kaggle.com/c/santa-2025) | Geometric packing | Normalised area ↓ | 68.781235 | 69.688323 | -1.32% |

↓ Lower is better. ↑ Higher is better. A positive relative margin favours the agent. These are retrospective local comparisons with historical winning scores, not official Kaggle rankings. The M5 Accuracy result uses the best evaluated candidate; using its exported forecast changes the overall result to **2 ahead, 1 tie and 7 behind**.

## Explore the project

- **[Competition guide (PDF)](docs/Kaggle_Game_Over_Competitions_Techniques_and_Results.pdf)** — what each challenge asks, methods, metrics and results.
- [Executive report (PDF)](docs/Kaggle_Game_Over_Short_Report.pdf) — a two-page summary.
- [Technical documentation](docs/README.md) — methodology, experimental history, scientific observations, module checks and reproduction instructions.
- [Source code](src/) · [Experimental outputs](assets/) · [Scorecard (CSV)](docs/scorecard.csv)
