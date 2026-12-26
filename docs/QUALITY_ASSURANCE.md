# Quality assurance

The quality-assurance (QA) layer verifies the consistency of the released research artifacts without making new scientific claims. The historical scorecard is a retrospective comparison against known winning references, and neither a passed checksum nor successful metric replay establishes independence, absence of leakage, or prospective model performance.

## Automated checks

| Layer | Check | Scope |
|---|---|---|
| Archive integrity | SHA-256 manifest, original report, and embedded CSV reconstruction | Byte-level validation of retained assets. |
| Regression and reporting | All 36 task-round records, 10 reference scores, per-round tallies, direction and relative margin, last attempt, scorecard and paper table | Numerical consistency of the release. |
| Selection integrity | M5 post-scoring best vs. exported hybrid; both final tallies | Detects a specific reporting discrepancy; does not establish selection chronology independently. |
| Module audit | Seven original checkers via `src/verify.py` | Recomputes retained scores or constraints to the extent supported by available data. |
| Bibliography | Check BibTeX and manuscript consistency, follow DOI resolvers, inspect registry metadata, and verify the alternative PDF | Network-dependent identifier/link checks; no automatic verification of citation support. |

The [test directory](../tests/README.md) contains deterministic unit and regression tests and a runner. Execute:

~~~bash
python tests/run_qa.py
python tests/run_qa.py --full
python tests/run_qa.py --full --dois
~~~

The runner writes machine-readable status, runtime, exit codes and separate logs under `build/qa/`. The default scope uses the standard library and does not contact the network. Full mode requires the pinned audit dependencies. DOI checks are explicitly opt-in and do not require Kaggle credentials. The checked-in [local QA record](qa_report.md) documents the release and follow-up checks. [Reference audit artifacts](../paper/references/README.md) preserve automated and manually reported access separately.

## Release criteria

Keep the archive manifest, paper score table, README table, English display scorecard, and task-round history mutually consistent. Fix or explicitly explain discrepancies; distinguish a failed numerical check from unavailable data. Preserve the original results, even when they are unfavorable. For a new experimental round, seal the predictions and selection rule before evaluating, retain the logs and data hashes, and use independent evaluation. A failure, an inconclusive network response, or a skipped stage must not be reported as a successful test.
