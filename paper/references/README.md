# References and DOI validation

This directory contains the 24 bibliography records cited in the version-16 research note, including 19 DOI-bearing entries and five entries for which the manuscript lists no DOI. The [BibTeX file](references.bib) is a structured companion to the self-contained printed bibliography; it preserves the latter's citation keys, available metadata, and DOI choices. The automated test enforces agreement of keys, DOI values, and the designated alternate PDF link. Author lists abbreviated in the manuscript remain abbreviated.

| File | Purpose |
|---|---|
| [references.bib](references.bib) | Reusable BibTeX database. |
| [check_dois.py](check_dois.py) | Standard-library DOI, registry, BibTeX consistency, and alternate PDF checker. |
| [doi_audit.csv](doi_audit.csv) | Most recent automated observations, with separate human-reported and alternate PDF fields. |
| [doi_audit_initial.csv](doi_audit_initial.csv) | Original unmodified automated observations. |
| [manual_checks.csv](manual_checks.csv) | Access observations reported by the project director on December 25, 2026. |

From the repository root:

~~~bash
python paper/references/check_dois.py --offline
python paper/references/check_dois.py --output build/doi_audit.csv
~~~

The script does not require a Python package installation. HTTP 403/503 responses are not proof of a nonexistent DOI. Manual observations are not rewritten as automated successes. The exit status reflects the automated reachability check, so a previously reported manual success does not make a current HTTP error pass. The alternative PDF is checked by its file signature as well as its HTTP response.

Brier's original DOI is retained. The [archived NOAA scan](https://web.archive.org/web/20171023012737id_/https://docs.lib.noaa.gov/rescue/mwr/078/mwr-078-01-0001.pdf) was retrieved with HTTP 200 and its three pages were inspected to confirm bibliographic identity. The direct publisher link was still blocked in the automated check. See the [QA record](../../docs/qa_report.md) for the combined evidence.
