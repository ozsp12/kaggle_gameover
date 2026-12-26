# Machine learning and optimization pipeline

[Project overview](../README.md) · [Reproduction](REPRODUCIBILITY.md) · [Quality assurance](QUALITY_ASSURANCE.md)

The central engineering result is a collection of seven computational modules spanning ten tasks. The conversational platform translated high-level research goals into code, generated and selected candidate solutions, executed evaluations, and reported outcomes. This document reconstructs that process from the released source, module documentation, and retained assets. It does not claim that the original sequence of all tool calls or candidate searches is recoverable; the public archive does not contain a complete execution log.

## Workflow

~~~mermaid
flowchart LR
    A[Human task specification] --> B[Agent: data and task contract]
    B --> C[Preparation and feature generation]
    C --> D[Baseline and candidate fitting]
    D --> E[Validation and selection]
    E --> F[Prediction or feasible solution]
    F --> G[Metric and constraint evaluation]
    G --> H[Recorded results and artifacts]
    H --> I[Independent QA]
    E -- new candidate --> D
~~~

The diagram presents a reference workflow rather than a reconstructed trace. Historical feedback was available in several tasks; in M5 Accuracy, candidate selection occurred after scoring, and the reported forecast differs from the exported hybrid. A new prospective study should freeze a candidate and its hash before releasing labels. Optimization differs from prediction because the objective itself may legitimately be queried throughout the search, subject to the agreed budget and constraints.

## Task-specific implementations

| Task | Data and preparation | Candidate construction and selection | Evaluation and retained evidence |
|---|---|---|---|
| M5 Accuracy | Daily product/store sales, calendar and price inputs; 1,941 days of training and a 28-day evaluation window. | Global Poisson LightGBM, 42 attributes, hierarchical aggregation; compare bottom-up and language-model-adjusted forecasts. | WRMSSE across 12 levels; [summary and aggregate losses](../assets/m5/). Best evaluated candidate was selected after scoring. |
| M5 Uncertainty | Point forecast means from M5 Accuracy; historical residuals and count dispersion. | Residual calibration and negative binomial distributions; nine quantiles. | WSPL, 12 levels and nine quantiles; [quantile loss table](../assets/m5/quantiles.csv). Not an independent replicate of Accuracy. |
| Higgs Boson | ATLAS event observables, labels and weights; stratified folds on training events. | LightGBM and neural networks with kinematic symmetries; regularized logistic stacking and threshold selection. | Weighted approximate median significance (AMS); [decisions and summed weights](../assets/higgs/). Earlier R1 private-score feedback was available. |
| Jigsaw | Text, toxicity and identity information; prior model representations, including an external MiniLM classifier. | Linear and word-pair models, recurrent models and tree correction; candidate selection on development data. | Bias-adjusted AUC, predictions, evaluation and [overlap checks](../assets/jigsaw/). Full historical caches are not public. |
| March Mania 2025 and 2026 | Historical season results, team identifiers, ratings, market information and polls; temporal validation through 2024. | Combine sports and market signals for men and ratings, polls and graph-based logistic regression for women; fixed logit combinations. | Brier loss; [252 scored games, fitted parameters, selection tables and paired bootstrap](../assets/march/). Public winner forecasts were retained for comparison. |
| Stolen Sleigh | Gift locations and weights; 1,000 kg capacity and route constraints. | Local route search and recombination of complete delivery solutions. | Weighted reindeer weariness; [candidate costs and routes](../assets/routes/). Full rescoring needs the original gifts file. |
| Prime Paths | City coordinates and identifiers; closed visit-once tour with a prime-dependent penalty. | Beam search over windows, route recombination and refinement. | Penalized distance; [candidate costs and tour](../assets/routes/). Full rescoring needs the cities file. |
| Workshop Tour | Family preference lists and sizes; 100 days and capacity limits. | Linear relaxations, column generation and restricted mixed-integer optimization. | Preference plus accounting cost; [daily occupancy, allocations and replay](../assets/workshop/). Equal reference score is not an independent global-optimality certificate. |
| Santa 2025 | Fixed tree polygon, 200 independent packing sizes. | Geometric search, local repair, rotations and candidate combination by size. | Sum of normalized squared bounding-box side lengths; [coordinates and stage costs](../assets/packing/). Independent geometric overlap checks. |

For detailed methods, parameter choices, source links, and scripts, see [M5](../src/m5/README.md), [Higgs](../src/higgs/README.md), [Jigsaw](../src/jigsaw/README.md), [March Mania](../src/march/README.md), [routes](../src/routes/README.md), [Workshop](../src/workshop/README.md), and [packing](../src/packing/README.md). Historical prediction and selection tables, source code, and analysis outputs are separate evidence surfaces; the existence of a score alone does not prove execution order, original design, or freedom from contamination.

## Engineering conventions for future experiments

Keep raw data, fitted models, selection logs, sealed predictions, and final evaluation outputs distinct. Use a new work directory and an explicit input manifest for every execution. Record a task ID, seed, input hashes, code revision, environment, command, validation strategy, candidate identifier, output hashes, time, and failures before consolidation. Implement metrics separately from model training and test their sign and constraints against known fixtures. The released archive remains immutable; new runs belong in separate versioned directories. The [ML pipeline engineering skill](../skills/ml-pipeline-engineering/SKILL.md) generalizes these practices to projects beyond Kaggle Game Over.
