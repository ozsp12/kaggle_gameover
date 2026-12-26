---
name: ml-pipeline-engineering
description: Design, implement, audit, or reproduce an end-to-end machine learning or mathematical optimization pipeline, including data contracts, leakage-safe evaluation, reproducible training, artifact management, testing, and release QA. Use for new computational projects and for reproducing individual Kaggle Game Over modules.
---

# Machine learning pipeline engineering

Scope: reusable software engineering and reproducibility skill for human or AI developers. For project-specific rounds, researcher interventions, and manuscript review, use [research-workflow](../research-workflow/SKILL.md). Read [the pipeline reference](../../docs/ML_PIPELINE.md), [reproduction commands](../../docs/REPRODUCIBILITY.md), and [QA requirements](../../docs/QUALITY_ASSURANCE.md) when working in this repository.

## Plan and establish contracts

- Record the task, expected outputs, metric and direction, constraints, baseline, evaluation population, stopping rule, permitted data, and compute budget. Clarify which decisions are supplied by a human, platform, or external source.
- Identify data by version, source, license, schema, units, row keys, target definition, timestamps, missing-value policy, and cryptographic hash. Keep raw inputs read-only and credentials outside the repository. Never fabricate missing data or treat a recreated artifact as the original.
- Fix training, validation, and untouched final evaluation before fitting. Use temporal splits for forecasting, grouped splits for shared entities, and stratification where appropriate. Fit transformations inside training folds. Audit duplicates and target leakage, including externally pretrained models and retrieval.
- Record the environment (Python, package versions, operating system, hardware, seeds), a minimal command, and the output directory before running expensive tasks.

## Implement and execute

- Separate ingestion/validation, transformation, model fitting, selection, inference/export, and scoring. Keep functions small and pure where useful. Provide CLI entry points with explicit inputs, outputs, configuration, and bounds; avoid hidden paths and silent defaults. Prefer existing module contracts over inventing incompatible abstractions.
- Establish a simple baseline and verify metrics on fixtures with known answers. Fit and select candidates using validation only. Record every attempted configuration, random seed, validation score, failure, resource use, and selection rule. Freeze selected predictions, parameters, and their hashes before an independent evaluator opens final labels.
- For optimization, represent a complete feasible candidate, verify constraints independently, and recompute the objective with documented tolerances. Report a known-reference gap separately from a certified optimality gap.
- Save immutable, versioned outputs and manifests. Use a new working directory for each run; do not overwrite archived predictions. Keep final scoring isolated from training and distinguish local scores, official leaderboard scores, and reconstructed references.

## Validate and deliver

1. Run schema, data integrity, unit, regression, and integration tests. Check metric orientation, numerical tolerances, prediction shape/range, unique IDs, expected cohort sizes, constraints, and reproducibility of reported numbers.
2. Run replay on retained artifacts before a costly retraining. Check the distinction between hash-identical, numerically equivalent, score-only, and non-reproducible stages. Report missing data, caches, dependencies, hardware, and logs as blockers, not passing tests.
3. Verify links and references, record commands/exit codes, and provide a concise QA report. Include code, data provenance, configuration, metrics, limitations, and instructions required for another engineer to reproduce the pipeline.
4. For this repository, use `python tests/run_qa.py --full` for local archive validation; optionally run `python paper/references/check_dois.py --output build/doi_audit.csv` online. For full training, follow the task module rather than assuming the historical artifacts contain all inputs.

A passing archive audit establishes internal integrity only. A prospective claim requires a preregistered evaluation, independently held labels, locked outputs, and an unexposed test environment.
