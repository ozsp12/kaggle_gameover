# Initial reorganization QA record

Date: December 25, 2026 (America/Sao_Paulo). This record describes the local QA executed against the existing round-five assets and released version 16, after reorganizing repository documentation. It is not a new experimental round. Python 3.12.16 was used with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Shapely 2.2.0.

| Check | Result | Evidence |
|---|---|---|
| Deterministic release and bibliography unit tests | PASS | 15 of 15 tests; checks include the paper and README tables, 36 evaluations, margins, transitions, and both M5 tallies. |
| Original scoreboard replay | PASS | All five round totals agree with the embedded historical report. |
| Offline module audit | PASS | 45 manifest hashes and 10 recorded scores verified; all seven module checkers completed. |
| Live DOI landing-page audit | PARTIAL | All 19 cited DOIs either resolved (11) or were confirmed in a registry despite the destination being unavailable (8: six HTTP 403, two HTTP 503). Five bibliography entries list no DOI. See the [row-level result](../paper/doi_audit.csv). |

Command: `python tests/run_qa.py --full --dois`. The offline stages returned zero; the complete command returned one because DOI destinations did not all respond successfully. This is a reachability limitation, not evidence of invalid DOI identifiers. The registry matches were checked against the exact DOI; the workflow did not verify each reference's scientific content.

The offline module audit checked the aggregate M5 errors and quantile losses, Higgs weights and decisions, Jigsaw archived integrity and selection, March inference from fitted state and bootstrap, Workshop occupancy costs, final route structure and hashes, and 20,100 packing placements. Complete original datasets and historical model caches were not obtained or used in these checks. No training, prospective evaluation, or full external-data rescoring was performed. Repository-level continuous integration is configured separately; this record reports the local execution only.
