# Kaggle Game Over

## Research paper

**[Agentic Capability in Machine Learning Competitions: A Retrospective Case Study under Possible Contamination](paper/Kaggle_Game_Over_Article_v16.pdf)**

AI-generated research note by ChatGPT (OpenAI), with critical review by Claude (Anthropic). Experiment conception and editorial direction: Osvaldo L. Santos-Pereira.

**[Read the full paper (PDF)](paper/Kaggle_Game_Over_Article_v16.pdf)** · [LaTeX source](paper/Kaggle_Game_Over_Article_v16.tex) · [BibTeX](paper/references/references.bib) · [QA report](docs/qa_report.md)

![Kaggle Game Over — AI agent versus Kaggle competition winners](assets/figures/cover.jpg)

## Research objective

Kaggle Game Over investigates the agentic capabilities of a conversational AI platform in the execution of end-to-end machine learning and mathematical optimization workflows, from translating high-level natural-language instructions into computational tasks to implementing models, evaluating solutions, and documenting findings. Ten historical Kaggle competitions serve as a retrospective experimental environment: their established metrics and winning scores provide reference points, but competitive performance is not the primary research objective. The human investigator defined the goals, directed successive rounds, and made methodological and editorial decisions without prescribing specific model architectures or algorithms. ChatGPT conducted the computational work and drafted the research note, which received critical review from Claude.

**Experimental scope:** 10 competitions · 5 rounds · 36 evaluations.

## Experimental results

**Reported retrospective comparison:** 3 scores superior to the historical winning reference · 1 tie · 6 inferior scores.

![Kaggle Game Over: relative margins against historical winning scores for all ten competitions](assets/figures/scorecard.png)

| Competition | Problem | Metric | Winning score | AI agent | Margin |
|---|---|---|---:|---:|---:|
| [M5 Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) | Sales forecasting | WRMSSE ↓ | 0.520438 | 0.505859 | **+2.80%** |
| [M5 Uncertainty](https://www.kaggle.com/c/m5-forecasting-uncertainty) | Demand uncertainty | WSPL ↓ | 0.154200 | 0.143032 | **+7.24%** |
| [Higgs Boson](https://www.kaggle.com/c/higgs-boson) | Particle classification | AMS ↑ | 3.805812 | 3.882502 | **+2.02%** |
| [Jigsaw](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) | Toxicity and fairness | Bias AUC ↑ | 0.947349 | 0.929282 | -1.91% |
| [March Mania 2025](https://www.kaggle.com/c/march-machine-learning-mania-2025) | Basketball predictions | Brier ↓ | 0.104115 | 0.115759 | -11.18% |
| [March Mania 2026](https://www.kaggle.com/c/march-machine-learning-mania-2026) | Basketball predictions | Brier ↓ | 0.109745 | 0.123998 | -12.99% |
| [Stolen Sleigh](https://www.kaggle.com/c/santas-stolen-sleigh) | Delivery routing | WRW / 10⁹ ↓ | 12.384507 | 12.399628 | -0.12% |
| [Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths) | Traveling salesman | Distance / 10⁶ ↓ | 1.513747 | 1.514654 | -0.06% |
| [Workshop Tour](https://www.kaggle.com/c/santa-workshop-tour-2019) | Family scheduling | Total cost ↓ | 68,888.043 | 68,888.043 | **0.00%** |
| [Santa 2025](https://www.kaggle.com/c/santa-2025) | Geometric packing | Normalized area ↓ | 68.781235 | 69.688323 | -1.32% |

↓ Lower is better. ↑ Higher is better. A positive relative margin favors the agent. These scores represent local retrospective comparisons, not official Kaggle rankings. For M5 Accuracy, the reported candidate was selected after scoring; using the exported forecast instead yields **2 superior scores, 1 tie, and 7 inferior scores**. The availability of released outcomes and some winning solutions or outputs, as well as the absence of an independent prospective evaluation, limits the interpretation of these results. The study therefore documents aspects of agentic workflow execution and evaluation integrity rather than establishing prospective competitive superiority.

## Explore the project

- **[Competition guide (PDF)](docs/Kaggle_Game_Over_Competitions_Techniques_and_Results.pdf)** — what each challenge asks, methods, metrics and results.
- [Executive report (PDF)](docs/Kaggle_Game_Over_Short_Report.pdf) — a two-page summary.
- [Technical documentation](docs/README.md) — [machine learning pipeline](docs/ML_PIPELINE.md), [reproduction guide](docs/REPRODUCIBILITY.md), and [quality assurance](docs/QUALITY_ASSURANCE.md).
- [Research context](context/README.md) · [Research workflow skill](skills/research-workflow/SKILL.md) · [ML pipeline engineering skill](skills/ml-pipeline-engineering/SKILL.md).
- [Scientific paper and reference validation](paper/README.md) · [Automated tests](tests/README.md).
- [Source code](src/) · [Experimental outputs](assets/) · [Scorecard (CSV)](assets/figures/scorecard.csv)

## About the Author

**Dr. Osvaldo L. Santos-Pereira**<br>
<a href="mailto:olsp@if.ufrj.br">✉</a> **E-mail:** [olsp@if.ufrj.br](mailto:olsp@if.ufrj.br)<br>
<a href="https://ozsp12.github.io/">🌐</a> **Academic website:** [https://ozsp12.github.io/](https://ozsp12.github.io/)<br>
<a href="http://lattes.cnpq.br/6730251976463283">🎓</a> **Lattes CV:** [http://lattes.cnpq.br/6730251976463283](http://lattes.cnpq.br/6730251976463283)<br>
<a href="https://orcid.org/0000-0003-2231-517X"><img src="https://cdn.simpleicons.org/orcid/A6CE39" height="22" alt="ORCID" align="absmiddle"></a> **ORCID:** [https://orcid.org/0000-0003-2231-517X](https://orcid.org/0000-0003-2231-517X)<br>
<a href="https://scholar.google.com/citations?user=HIZp0X8AAAAJ&amp;hl=en"><img src="https://cdn.simpleicons.org/googlescholar/4285F4" height="22" alt="Google Scholar" align="absmiddle"></a> **Google Scholar:** [https://scholar.google.com/citations?user=HIZp0X8AAAAJ&hl=en](https://scholar.google.com/citations?user=HIZp0X8AAAAJ&hl=en)<br>
<a href="https://www.researchgate.net/profile/Osvaldo-Santos-Pereira"><img src="https://cdn.simpleicons.org/researchgate/00CCBB" height="22" alt="ResearchGate" align="absmiddle"></a> **ResearchGate:** [https://www.researchgate.net/profile/Osvaldo-Santos-Pereira](https://www.researchgate.net/profile/Osvaldo-Santos-Pereira)<br>
<a href="https://github.com/ozsp12"><img src="https://cdn.simpleicons.org/github/888888" height="22" alt="GitHub" align="absmiddle"></a> **GitHub:** [https://github.com/ozsp12](https://github.com/ozsp12)<br>
<a href="https://br.linkedin.com/in/ozsp12">in</a> **LinkedIn:** [https://br.linkedin.com/in/ozsp12](https://br.linkedin.com/in/ozsp12)<br>
<a href="https://substack.com/@olsp1982"><img src="https://cdn.simpleicons.org/substack/FF6719" height="22" alt="Substack" align="absmiddle"></a> **Substack:** [https://substack.com/@olsp1982](https://substack.com/@olsp1982)<br>
<a href="https://medium.com/@ozsp12"><img src="https://cdn.simpleicons.org/medium/888888" height="22" alt="Medium" align="absmiddle"></a> **Medium:** [https://medium.com/@ozsp12](https://medium.com/@ozsp12)<br>
<a href="https://www.youtube.com/@ozlsp12"><img src="https://cdn.simpleicons.org/youtube/FF0000" height="22" alt="YouTube" align="absmiddle"></a> **YouTube (Education):** [https://www.youtube.com/@ozlsp12](https://www.youtube.com/@ozlsp12)<br>
<a href="https://www.youtube.com/@olsp1982"><img src="https://cdn.simpleicons.org/youtube/FF0000" height="22" alt="YouTube" align="absmiddle"></a> **YouTube (Research):** [https://www.youtube.com/@olsp1982](https://www.youtube.com/@olsp1982)<br>
<a href="https://x.com/ozsp12"><img src="https://cdn.simpleicons.org/x/888888" height="22" alt="X" align="absmiddle"></a> **X:** [https://x.com/ozsp12](https://x.com/ozsp12)<br>
**SSRN:** [Author page](https://papers.ssrn.com/Sol3/Cf_Dev/AbsByAuth.cfm?per_id=7403100)
