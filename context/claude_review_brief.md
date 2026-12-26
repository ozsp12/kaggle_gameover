# Kaggle Game Over
## How much technical guidance does a user need to provide to an AI agent?

**Historical brief for scientific review, December 18, 2026**

*Editorial update:* This is the original review brief, retained in English for provenance. Claude subsequently reviewed the manuscript; the released [version 16](../paper/Kaggle_Game_Over_Article_v16.pdf) supersedes its scientific interpretation. The favorable historical M5 Accuracy score was selected after evaluation; counting the exported hybrid instead yields two superior scores, one tie, and seven inferior scores. No prospective victory is established.  
[Repository](https://github.com/ozsp12/project_kaggle_gameover) · [Version reviewed](https://github.com/ozsp12/project_kaggle_gameover/tree/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a) · [Historical graphical report](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/Kaggle_rodada_5.png) · [Evaluation history](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/attempts.csv)

### 1. The experiment

A researcher experienced in machine learning deliberately gave everyday-language instructions, simulating a novice user's interaction. The agent selected methods, wrote code, ran models, checked constraints and organised outputs. The researcher defined the target of reaching the champions, requested further attempts, demanded scientific rigor and requested specific analyses including bootstrap. This distinction allows us to study how much technical execution was delegated and which decisions remained under human control.

The study includes ten competitions selected for the project, six predictive and four optimization tasks. Difficulty was a qualitative selection criterion. There were **36 evaluations in five rounds**. An evaluation denotes a solution chosen for a particular competition and round; internal validation candidates are excluded from this count.

### 2. What was observed

The reported retrospective scores exceeded the historical winning references in three competitions, tied one, and fell behind in six. Scores were measured locally. References are the `PrivateScoreFullPrecision` field of [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle), with team and submission identified in the [pinned scorecard](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/scoreboard.csv). Arrows indicate the direction of improvement. Figures are rounded for display only.

| Competition | Metric | Winner | Project | Origin | Result |
|---|---|---:|---:|---:|---|
| [M5 Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) | ↓ WRMSSE | 0.520438 | 0.505859 | R1 | Ahead |
| [M5 Uncertainty](https://www.kaggle.com/c/m5-forecasting-uncertainty) | ↓ WSPL | 0.154200 | 0.143032 | R1 | Ahead |
| [Higgs Boson](https://www.kaggle.com/c/higgs-boson) | ↑ AMS | 3.805812 | 3.882502 | R2 | Ahead |
| [Jigsaw](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) | ↑ Bias AUC | 0.947349 | 0.929282 | R5 | Behind |
| [March Mania 2025](https://www.kaggle.com/c/march-machine-learning-mania-2025) | ↓ Brier | 0.104115 | 0.115759 | R5 | Behind |
| [March Mania 2026](https://www.kaggle.com/c/march-machine-learning-mania-2026) | ↓ Brier | 0.109745 | 0.123998 | R5 | Behind |
| [Workshop Tour](https://www.kaggle.com/c/santa-workshop-tour-2019) | ↓ Cost | 68,888.043432 | 68,888.043432 | R2 | Tie |
| [Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths) | ↓ Penalized distance | 1,513,747.36 | 1,514,653.67 | R5 | Behind |
| [Stolen Sleigh](https://www.kaggle.com/c/santas-stolen-sleigh) | ↓ Weighted weariness | 12,384,507,107.55 | 12,399,628,213.94 | R5 | Behind |
| [Santa 2025](https://www.kaggle.com/c/santa-2025) | ↓ Normalized area | 68.781235 | 69.688323 | R5 | Behind |

The scorecard uses the latest recorded attempt for each competition, with the M5 Accuracy post-scoring selection exception described above. The [round history](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/rounds.csv) contained ten evaluations in R1, eight in R2 and six in each following round. Scores for tasks that had already reached the target were carried over. The aggregate scorecard stabilized in the second round, though all six re-evaluated scores improved in the fifth.

**Progress depends on task type.** Of 26 comparisons between consecutive attempts at the same task, 24 improved: 13 of 13 in optimization and 11 of 13 in prediction or classification. The two regressions occurred in March Mania 2025. Optimization can query cost during search and preserve the best feasible solution. Predictive selection may improve validation while worsening performance on new data. Attempts share information, and tasks reaching the target exit the search. Thus 24/26 describes the trajectory rather than estimating a probability of future success.

### 3. Four results that constrain the interpretation

**[M5](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/m5/summary.csv).** In Accuracy, the best of six variants was identified after evaluation on the same window. LightGBM without language-model adjustment attained error 0.505859. Full hybrid adjustment raised error to 0.533909. Here the advantage came from the model implemented by the agent. Incorporating direct language-model forecasts increased error. Uncertainty reused the Accuracy means, making the two observations dependent.

**[Jigsaw](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/jigsaw/results.json).** The score rose from 0.926042 to 0.929282 in R5. After removal of known overlaps with both training datasets, it was 0.928876 across 95,651 texts. This subset measures sensitivity to repetition and has a different population than the official scoreboard.

**[March Mania](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/march/scores.json).** The paired bootstrap used 200,000 replicates per edition, resampling 63 men's and 63 women's games with replacement. R5 beat the winner's public forecast in 4.13% of 2025 replicates and 4.48% of 2026 replicates. In both years, the 95% interval of the Brier difference between R5 and R4 included zero. Frequencies are conditional on observed games and fixed models. In 2025, rounded public probabilities reproduce the official score to approximately 1.52 × 10⁻⁸.

**[Workshop](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/src/workshop/README.md).** Two allocations differ in the day chosen for six families while preserving the same daily attendance and costs. This equivalence explains how distinct prediction files can attain the same score. Certifying global optimality requires an independent proof.

### 4. What is missing to support a paper?

The current material supports a case study of technical delegation, solution selection and reproducibility. The hypothesis that any person without technical training could obtain equivalent performance remains open. The researcher knew earlier round results. Access to historical solutions, possible model exposure during pretraining and lack of a uniform budget limit causal interpretation.

**Proposed confirmatory question.** Under the same budget, does expert technical guidance improve the agent's final solution compared with instructions that describe only the task and metric?

1. **Paired comparison.** Sample unseen tasks by category and difficulty according to public criteria. In independent sessions, compare simple instructions, expert guidance and an appropriate automated baseline. Hold model, tools, time, cost and data fixed. To study user experience, recruit actual novices and experts in a separate design.
2. **Protected evaluation.** Preregister the hypothesis, unit of analysis, minimum relevant difference and stopping rule. In prediction, hold labels with an external evaluator and release the score only after outputs are frozen. For optimization, fix the query budget, record cost and time and validate feasibility on new instances.
3. **Analysis.** Estimate paired differences by task, with nested repetitions and uncertainty intervals. Plan the number of tasks for desired precision. Report failures and costs, including human time and interventions. Separate by task family and prevent multiple seeds from inflating the count of independent tasks.
4. **Reproduction.** Preserve prompts, intervention messages, versions, seeds, consumption, environment and execution records. The [verifier](https://github.com/ozsp12/project_kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/src/verify.py) covers seven modules today. Jigsaw retraining requires intermediate files; March Mania starts from fitted parameters; optimization searches preserve selected stages.

### 5. Request for Claude's scientific review

> Act as a reviewer of a paper on machine learning and human–AI interaction. Based on the results and limitations above, what is the most defensible scientific contribution of Kaggle Game Over? Assess whether the current study could support a reproducibility paper or requires prospective data collection. What would be your primary reason to reject it today?
>
> Compare the proposed contribution with MLE-bench [1], the search strategies of Toledo et al. [2] and ALE-Bench [3]. Propose a minimum experiment isolating the effect of human guidance from additional computation. Define comparison arms, task as the unit of analysis or a justified alternative, primary endpoint, contamination control, stopping rule and sample-size calculation. Explain what would change with actual novice participants.
>
> Prioritize three actionable changes; identify which analyses can use existing files and which require new data. Suggest a title, two suitable venues and verifiable references. Distinguish evidence, conjectures and recommendations. Indicate which files you were actually able to inspect.

### Positioning references

1. Chan, J. S. et al. (2024). [MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering](https://arxiv.org/abs/2410.07095). *arXiv:2410.07095*. Agent evaluation on 75 Kaggle competitions.
2. Toledo, E. et al. (2025). [AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench](https://arxiv.org/abs/2507.02554). *arXiv:2507.02554*. Candidate exploration and selection.
3. Imajuku, Y. et al. (2025). [ALE-Bench: A Benchmark for Long-Horizon Objective-Driven Algorithm Engineering](https://arxiv.org/abs/2506.09050). *arXiv:2506.09050*. Agent assessment on optimization problems.
4. Kapoor, S. et al. (2024). [REFORMS: Consensus-based Recommendations for Machine-learning-based Science](https://doi.org/10.1126/sciadv.adk3452). *Science Advances*, 10, eadk3452. Transparency and experimental-validity recommendations.
