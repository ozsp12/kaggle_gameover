# Kaggle Game Over
## Can an AI agent match Kaggle competition winners?
Osvaldo L. Santos-Pereira, PhD | UFRJ

We selected ten difficult Kaggle challenges and asked a ChatGPT-based agent, using everyday-language prompts, to approach the winning scores. The agent chose techniques, wrote and ran code, then revised its solutions over five rounds (36 recorded attempts). The researcher intentionally used non-technical instructions to set objectives and request follow-up tests, rather than prescribing models.

## Final scorecard
**3 ahead of winner · 1 tie · 6 behind winner**

| Kaggle challenge | Winning team | Metric | Winner | Project | Margin | Result |
|---|---|---|---:|---:|---:|---|
| [M5 Forecasting – Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) | YeonJun IN_STU | WRMSSE ↓ | 0.520438 | 0.505859 | +2.80% | Ahead |
| [M5 Forecasting – Uncertainty](https://www.kaggle.com/c/m5-forecasting-uncertainty) | Everyday Low SPLices | WSPL ↓ | 0.154200 | 0.143032 | +7.24% | Ahead |
| [Higgs Boson ML Challenge](https://www.kaggle.com/c/higgs-boson) | Gábor Melis | AMS ↑ | 3.805812 | 3.882502 | +2.02% | Ahead |
| [Jigsaw Unintended Bias](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) | [ods.ai] Toxiciology | Bias AUC ↑ | 0.947349 | 0.929282 | -1.91% | Behind |
| [March Machine Learning Mania 2025](https://www.kaggle.com/c/march-machine-learning-mania-2025) | mohammad odeh | Brier ↓ | 0.104115 | 0.115759 | -11.18% | Behind |
| [March Machine Learning Mania 2026](https://www.kaggle.com/c/march-machine-learning-mania-2026) | harry | Brier ↓ | 0.109745 | 0.123998 | -12.99% | Behind |
| [Santa's Stolen Sleigh](https://www.kaggle.com/c/santas-stolen-sleigh) | Potassium cyanide | WRW / 10⁹ ↓ | 12.384507 | 12.399628 | -0.12% | Behind |
| [Traveling Santa 2018 – Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths) | Prime Mover | Cost / 10⁶ ↓ | 1.513747 | 1.514654 | -0.06% | Behind |
| [Santa's Workshop Tour 2019](https://www.kaggle.com/c/santa-workshop-tour-2019) | felixoneberlin | Total cost ↓ | 68,888.043432 | 68,888.043432 | 0.00% | Tie |
| [Santa 2025 – Christmas Tree Packing](https://www.kaggle.com/c/santa-2025) | Jeroen Cottaar | Area score ↓ | 68.781235 | 69.688323 | -1.32% | Behind |

↓ lower is better; ↑ higher is better. Positive margin favors the project. The Stolen Sleigh and Prime Paths scores are scaled as indicated. The table uses the last recorded score per challenge, with the M5 Accuracy post-scoring selection exception described below; winner scores come from the archived private leaderboard.

**Metrics in plain English.** WRMSSE and WSPL assess retail forecast errors and uncertainty; AMS measures signal-selection quality; Bias AUC measures toxicity ranking while accounting for identity groups; Brier measures probability errors. The optimization metrics measure delivery, routing, scheduling or packing costs.

These are retrospective local scores, not official Kaggle ranks. In M5 Accuracy the best evaluated candidate beat the reference, but the exported hybrid forecast scored 0.533909 and did not. Counting that export instead gives **2 ahead, 1 tie, 7 behind**.

## What the agent built

| Kaggle challenge | Problem | Techniques used |
|---|---|---|
| [M5 Forecasting – Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) | Forecast daily sales for Walmart products and stores, 28 days ahead. | LightGBM gradient-boosted trees trained on historical sales, calendar and prices. Tested LLM adjustments to aggregate forecasts. |
| [M5 Forecasting – Uncertainty](https://www.kaggle.com/c/m5-forecasting-uncertainty) | Estimate a range of possible future daily sales, rather than one value. | Reused LightGBM forecasts; estimated uncertainty from historical errors and fitted statistical demand distributions. Produced nine quantiles. |
| [Higgs Boson ML Challenge](https://www.kaggle.com/c/higgs-boson) | Identify simulated particle collisions likely to contain the Higgs signal. | Combined a tree ensemble and two neural networks, then used logistic regression to combine their scores and select events. |
| [Jigsaw Unintended Bias](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) | Rank potentially toxic comments while reducing errors involving identity groups. | Combined linear models, pairwise classifiers and a tree-based correction to improve the toxicity score. |
| [March Machine Learning Mania 2025](https://www.kaggle.com/c/march-machine-learning-mania-2025) | Predict the probability of victory in NCAA men's and women's basketball games. | Combined sports ratings and market information for men, and ratings, polls and graph-based logistic regression for women. |
| [March Machine Learning Mania 2026](https://www.kaggle.com/c/march-machine-learning-mania-2026) | Repeat the basketball forecasting task for the next tournament season. | Applied the same modeling and combination procedure to the 2026 matchups; compared predictions with the winning forecasts. |
| [Santa's Stolen Sleigh](https://www.kaggle.com/c/santas-stolen-sleigh) | Allocate gifts to delivery trips and minimize the distance travelled weighted by the remaining load. | Used route recombination and local search to improve delivery orders and trip assignments. |
| [Traveling Santa 2018 – Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths) | Visit every city while minimising distance and additional penalties on selected legs. | Recombined routes and refined the visiting order using local cost improvements. |
| [Santa's Workshop Tour 2019](https://www.kaggle.com/c/santa-workshop-tour-2019) | Assign families to preferred days while respecting daily visitor capacity. | Used restricted integer programming to search for feasible allocations and reduce preference and attendance costs. |
| [Santa 2025 – Christmas Tree Packing](https://www.kaggle.com/c/santa-2025) | Fit tree-shaped polygons into the smallest possible boxes without overlap. | Refined positions and rotations using geometric optimization, checking feasibility and packing cost. |

## What we learned

The agent produced competitive solutions and improved all six tasks revisited in the final round. However, it did not match or exceed every champion. Previous test feedback was available for several tasks, and the two retail results share a forecasting model. The experiment demonstrates technical delegation; it does not establish that a novice user would achieve the same results.

Project files: [Kaggle Game Over](https://github.com/ozsp12/project_kaggle_gameover). Leaderboard source: [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle).
