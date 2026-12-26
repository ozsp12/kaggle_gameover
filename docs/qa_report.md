# Release and bibliography QA record

Date: December 25, 2026 (America/Sao_Paulo). This record covers the round-five archive, the version-16 release, and its subsequent citation-link correction. It is not a new experimental round. Python 3.12.16 was used with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Shapely 2.2.0.

| Check | Result | Evidence |
|---|---|---|
| Deterministic release and bibliography unit tests | PASS | 17 of 17; includes BibTeX/manuscript keys and DOIs, 36 evaluations, margins, transitions, and both M5 tallies. |
| Original scoreboard replay | PASS | All five round totals agree with the embedded historical report. |
| Offline module audit | PASS | 45 manifest hashes and 10 recorded scores verified; all seven checkers completed. |
| LaTeX and PDF correction | PASS | Compiled twice; eight pages retained, no overfull lines or unresolved citations reported. Only the final bibliography page changed in extracted text; original Brier DOI and new archived PDF link are present. |
| DOI identifiers | PASS | All 19 cited DOIs resolved directly or were matched exactly to registration metadata. Five entries list no DOI. |
| Automated DOI landing-page access | PARTIAL | 13 direct HTTP 200 responses; six HTTP 403 responses, all six confirmed in Crossref. |
| Combined reference access | PASS | 13 current automated DOI successes, five remaining DOI destinations reported accessible by the project director, and one verified archived PDF alternative for Brier (1950). |

## Bibliographic evidence

The initial audit returned 11 direct successes and eight blocked destinations (six HTTP 403, two HTTP 503). The project director subsequently reported manually opening seven of those eight destinations; Brier's publisher page remained unavailable. This is a human-reported access check, not an independent automated observation. In the follow-up automated test, two previously unavailable arXiv destinations resolved normally, bringing direct successes to 13. The six other DOI destinations returned HTTP 403 and were registered in Crossref. Of these six, five had been reported accessible manually; Brier's DOI was retained and a separate [archived NOAA PDF](https://web.archive.org/web/20171023012737id_/https://docs.lib.noaa.gov/rescue/mwr/078/mwr-078-01-0001.pdf) was added. The PDF returned HTTP 200, had a valid PDF signature, and contained the three-page article. The combined access evidence therefore covers all 19 DOI-bearing references without claiming 19 automated DOI resolutions.

The [reference directory](../paper/references/README.md) contains the [BibTeX database](../paper/references/references.bib), [initial automated CSV](../paper/references/doi_audit_initial.csv), [manual observations](../paper/references/manual_checks.csv), and [follow-up CSV](../paper/references/doi_audit.csv). A registered identifier or accessible PDF does not establish the scientific relevance or accurate interpretation of each citation.

Command: `python tests/run_qa.py --full --dois`. The offline stages returned zero; the complete command returned one because six publisher destinations did not respond successfully to automated requests. This is retained deliberately to distinguish current HTTP reachability from combined reference access.

## Scope of the experimental audit

The offline module audit checked the aggregate M5 errors and quantile losses, Higgs weights and decisions, Jigsaw archived integrity and selection, March inference from fitted state and bootstrap, Workshop occupancy costs, final route structure and hashes, and 20,100 packing placements. Complete original datasets and historical model caches were not obtained or used in these checks. No training, prospective evaluation, or full external-data rescoring was performed. Repository-level continuous integration is configured separately; this record reports local execution only.
