---
name: research-workflow
description: Conduct Kaggle Game Over work when the user requests a new round, scorecard audit, comparison with winners, March Mania bootstrap, report update, or preparation of material for Claude's scientific review.
---

# Research workflow — Kaggle Game Over

Scope: project-specific skill for the human–AI research and editorial workflow, not the general implementation skill. Use [ML pipeline engineering](../ml-pipeline-engineering/SKILL.md) for reusable engineering procedures.

Read the [background](../../context/README.md) and [technical documentation](../../docs/README.md). Run commands from the repository root. Identify the starting commit and last validated round. Distinguish three requests.

- **Audit or summary:** check existing evidence without retraining or creating a round.
- **New round:** record the experimental design, run only the requested tasks, and validate results before updating the scorecard.
- **Scientific review:** use the review section below. Separate measured outcomes, hypotheses and recommendations.

## 1. Verify the reference

With Python 3.12 and an active virtual environment, execute the commands required by the scope.

```bash
python src/scoreboard.py
python -m pip install -r requirements.txt
python src/verify.py
```

The first command verifies the three round-five CSVs against the original PNG. The last checks the manifest and available modules. To recalculate metrics requiring external data, consult the file list in the technical documentation and run `python src/verify.py --data data`. Report checks run, failures and checks dependent on missing inputs. Checking archived outputs does not establish that training was reproduced.

Preserve round five as an immutable reference. `--write` in `src/scoreboard.py` rebuilds historical CSVs from the PNG; never use it to incorporate a new round. If a discrepancy appears, locate the source before consolidating affected results.

## 2. Record the plan before execution

Determine the next round from the history. If the request is to retry pending tasks, select those behind the champion in the last validated round; document the others as carried-over scores. For each task record the following in `assets/rNN/plan.md` (NN is a two-digit round number).

- Hypothesis, proposed change, human intervention, agent version, tools, seeds, time or cost limit and stopping rule.
- Data identification, license, cutoffs, splits, metric, direction of improvement and solution-selection criterion.
- Winning team, submission ID and `PrivateScoreFullPrecision` from [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). If precision or equivalence of evaluation is missing, mark the comparison inconclusive.

Keep scripts in `src/` and task-versioned outputs in `assets/rNN/<slug>/`. Record commands, dependencies, times and SHA-256 hashes. Do not publish credentials or files subject to redistribution restrictions.

## 3. Execute according to problem type

**Forecasting and classification.** Separate training, validation and test. Check duplicates, groups and temporal order. Choose the variant on validation and record the predictions' hash before opening final labels. If a split has already informed decisions, classify the analysis as exploratory. In M5, identify the effective predictor, compare with and without language-model adjustment and record dependency between the two tasks. In Jigsaw, distinguish the deduplicated subset from the official population.

**Optimization.** Preserve the complete solution. Use an independent checker to verify every constraint and recompute the objective. Reject infeasible solutions. A score equal to the champion does not certify global optimality. To claim optimality, present a proof or matching certified bound.

**March Mania.** Align year, ID, team orientation and outcome of each game. Distinguish public forecasts, reconstructions and own models. Calculate mean Brier per model. To reproduce the historical analysis, use 200,000 replicates per season, sampling 63 men's and 63 women's games with replacement. Use the same indices for every model. Record seed, ties, frequency of lower Brier and the 95% percentile interval of paired differences. For first place among several models, compare all in each replicate. Identify pairwise results separately. Explain game dependence and conditional interpretation.

## 4. Consolidate without erasing regressions

1. Record one row per task and actually evaluated round in the versioned cumulative history. Keep internal candidates and failures in a separate log. Confirm uniqueness of `(round, slug)`.
2. Compare decimal values before rounding. For a positive reference, compute `100 × s × (project − champion) / champion`, where `s = +1` for maximization and `s = −1` for minimization. Positive values favour the project. If the reference is zero, report the oriented difference in metric units. Do not aggregate percentages from distinct metrics.
3. Use the last valid attempt per task. Preserve the historical M5 exception explicitly; do not repeat post-scoring selection in a prospective experiment. Indicate carried-over score origins and failures of the current round. Separate historical best from latest. Check that category totals, including inconclusive results, cover all tasks.
4. Generate `attempts.csv`, `rounds.csv`, `scoreboard.csv`, a linked PNG and manifest in `assets/rNN/`. Create or adapt a checker for the version. Check tables, images and hashes against per-model outputs. Preserve historical checkers.
5. Update the project summary and root links only with validated results; run `python tests/run_qa.py --full` before release. Report scoreboard, changes since the previous round, uncertainty, failures and files. Distinguish local evaluation from official ranking.

## 5. Prepare scientific review

Use the [original review brief](../../context/claude_review_brief.md) as the historical template. For a later review, create a new dated file with pinned commit links, results, limitations and questions. Ask the reviewer for the supported scientific claim, strongest objections, minimum controls, a confirmatory experiment and publication criteria. Request verifiable references and priorities by impact and cost.

Send the external query only when requested. Record any review received in a separate file with date and origin. If no reply arrives, mark the review pending. For every suggestion, record the decision, rationale and evidence needed.

## Example

> Follow skills/research-workflow/SKILL.md and audit the last round. Compare the latest and best score per task, identify regressions and prepare three questions for Claude. Preserve historical results.
