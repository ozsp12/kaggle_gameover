# Automated tests

Run `python tests/run_qa.py` for deterministic tests and archived scoreboard replay. Install `requirements.txt` and add `--full` to run the original seven module checkers. Add `--dois` to check the paper's DOI links online. Tests use the standard library unless the full module audit is requested. Machine-readable output and stage logs are written to ignored `build/qa/`, and requested failures produce a nonzero exit code.

The release tests cover checksums, all 36 evaluation records, historical scoring rules, round totals, task transitions, both M5 reporting conventions, paper and README score tables, and DOI parsing/status handling. The CI workflow runs the offline full audit on repository changes. It does not rerun training or use external data. See [QA documentation](../docs/QUALITY_ASSURANCE.md) for evidence boundaries.
