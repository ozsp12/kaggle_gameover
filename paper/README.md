# Scientific research note

[Agentic Capability in Machine Learning Competitions: A Retrospective Case Study under Possible Contamination (PDF)](Kaggle_Game_Over_Article_v16.pdf) · [LaTeX source](Kaggle_Game_Over_Article_v16.tex)

Version 16 is the released research note. It examines agentic execution, candidate selection, and evaluation integrity rather than claiming prospective wins. The PDF and self-contained LaTeX source are unchanged from the original release. The historical revision analyzed in the paper is `3d39c97b7dc7`; the repository reorganization and additional QA are subsequent engineering work, not new experimental evidence.

## Build and verify

From the repository root:

~~~bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error Kaggle_Game_Over_Article_v16.tex
pdflatex -interaction=nonstopmode -halt-on-error Kaggle_Game_Over_Article_v16.tex
cd ..
python paper/check_dois.py --output build/doi_audit.csv
~~~

The Python checker reads every bibliography entry directly from the released LaTeX, inventories DOI links (including escaped percent encodings), follows the DOI resolver, and records the HTTP status and final URL. If a publisher denies access, it tries registration metadata from Crossref and DataCite. Entries without a DOI are recorded explicitly, not counted as failed DOI resolution. The [initial DOI audit](doi_audit.csv) records the online check performed during this reorganization. A registered DOI or accessible landing page does not validate authorship, citation support, or article content. Run the command with Internet access; the CSV distinguishes resolution, registered-but-unreachable destinations, and inconclusive network errors. Use `--offline` to inventory entries without network requests. The [quality assurance guide](../docs/QUALITY_ASSURANCE.md) explains the release checks.

For engineering and reproduction details, see [docs](../docs/README.md).
