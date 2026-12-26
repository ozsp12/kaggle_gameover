# Scientific research note

[Agentic Capability in Machine Learning Competitions: A Retrospective Case Study under Possible Contamination (PDF)](Kaggle_Game_Over_Article_v16.pdf) · [LaTeX source](Kaggle_Game_Over_Article_v16.tex)

Version 16 is the released research note. It examines agentic execution, candidate selection, and evaluation integrity rather than claiming prospective wins. The PDF and self-contained LaTeX source retain version 16; the only post-release editorial change is the archived PDF link added to Brier (1950). The historical revision analyzed in the paper is `3d39c97b7dc7`; the repository reorganization and additional QA are subsequent engineering work, not new experimental evidence.

## Build and verify

From the repository root:

~~~bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error Kaggle_Game_Over_Article_v16.tex
pdflatex -interaction=nonstopmode -halt-on-error Kaggle_Game_Over_Article_v16.tex
cd ..
python paper/references/check_dois.py --output build/doi_audit.csv
~~~

The [references directory](references/README.md) contains the structured [BibTeX database](references/references.bib), the DOI checker, and the [latest audit CSV](references/doi_audit.csv). The checker validates the exact keys and DOIs against the manuscript, follows DOI resolvers, queries registry metadata when needed, and separately records reported manual access and the status of the archived Brier PDF. The self-contained printed bibliography is retained to preserve its formatting and citation order. Run with Internet access or use `--offline` to check consistency without network requests. See the [quality assurance guide](../docs/QUALITY_ASSURANCE.md).

For engineering and reproduction details, see [docs](../docs/README.md).
