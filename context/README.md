# Kaggle Game Over | Project background

The scientific objective is to investigate the extent to which a conversational AI agent can execute a machine learning workflow from high-level natural-language instructions. An experienced researcher simulated a novice user's prompts while retaining control of objectives, decisions to continue, scientific criteria, and requests for statistical analyses. The agent selected algorithms, implemented code, and evaluated models; the historical competition scores provide comparison references, not evidence of prospective wins. The experiment does not measure the performance of actual novices, and the distinction between delegated computational work and human direction is central to its interpretation.

## Resuming the work

- To conduct a round, audit results or update documentation, follow the [research workflow skill](../skills/research-workflow/SKILL.md).
- For external scientific review, use the [historical brief prepared for Claude](claude_review_brief.md). The original brief dates to December 18, 2026; subsequent critical reviews informed the [released research note, version 16](../paper/Kaggle_Game_Over_Article_v16.pdf).
- For figures and methods, consult the [technical documentation](../docs/README.md), [code](../src/) and [model outputs](../assets/).
- For implementing or reproducing a pipeline, use the [ML pipeline engineering skill](../skills/ml-pipeline-engineering/SKILL.md).

## What changed in five rounds

The selection includes six predictive and four optimization tasks chosen according to qualitative difficulty criteria. It does not establish a ranking of Kaggle's ten hardest competitions. The [history](../assets/attempts.csv) contains 36 evaluations, each corresponding to a selected solution in a competition and round. The [scorecard](../assets/scoreboard.csv) uses the last recorded score per task, including regressions; M5 Accuracy is an exception because its reported candidate was selected after scoring rather than using the exported forecast.

| Round | New evaluations | Carried over | Ahead | Tied | Behind |
|---|---:|---:|---:|---:|---:|
| 1 | 10 | 0 | 2 | 0 | 8 |
| 2 | 8 | 2 | 3 | 1 | 6 |
| 3 | 6 | 4 | 3 | 1 | 6 |
| 4 | 6 | 4 | 3 | 1 | 6 |
| 5 | 6 | 4 | 3 | 1 | 6 |

In R1, M5 Accuracy and M5 Uncertainty exceeded the reference. In R2, Higgs Boson also exceeded it and Workshop Tour tied. All four scores were carried over. From R4 to R5, all six new attempts improved without changing the [aggregate scorecard](../assets/rounds.csv). Of 26 consecutive comparisons within tasks, 24 improved. Both regressions occurred in March Mania 2025. Optimization search can retain the best feasible solution, while predictive models may lose performance outside validation. Moreover, tasks leave the search once the target is reached. These conditions limit the use of 24/26 as evidence about future attempts.

## Questions for investigation

**Who produced the forecast?** In [M5 Accuracy](../assets/m5/summary.csv), the LightGBM implemented by the agent attained error 0.505859. The fully language-model-adjusted variant attained 0.533909, worse on this metric. Selection among six variants used the evaluated window, and M5 Uncertainty reused the Accuracy means. Future work should isolate automation, direct forecasting and model selection.

**How much does the game sample matter?** In [March Mania](../assets/march/scores.json), R5 beat the winners' public forecasts in 4.13% of 2025 resamples and 4.48% in 2026. The frequencies depend on observed games and fixed forecasts. The 95% interval for the difference between R5 and R4 included zero in both editions.

## Proposed next experiment

Compare everyday-language prompts and technical instructions in independent sessions using identical tasks, tools and budgets. Record selection criteria in advance, freeze predictions before revealing labels and report failures. Use new tasks for confirmatory testing. Treat the current five rounds as exploratory and document every human intervention.
